"""Private, restartable Auto Profiler frame cache. No executable state is deserialized."""
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _file(path, contents=False):
    p = Path(path).resolve(strict=True)
    st = p.stat()
    result = [str(p), st.st_size, st.st_mtime_ns]
    if contents:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(block)
        result.append(h.hexdigest())
    return result


def atomic(path, text):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", delete=False, dir=path.parent) as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


class Journal:
    def __init__(self, job):
        import torch
        plan = job["plan"]
        models = {k: _file(v) for k, v in plan.items() if k.endswith("_path") and v}
        material = dict(schema=4, plan=plan, models=models, settings=job.get("settings"), size=job["size"],
                        spec=job["auto"], lora=_file(job["lora"], True),
                        references=[_file(p, True) for p in job["baselines"]],
                        runtime=[str(torch.__version__), torch.cuda.get_device_name(0) if torch.cuda.is_available()
                                 else "cpu"])
        if job["auto"].get("benchmark"):
            material.update(photos=job.get("photo_signature"))
        if job.get("checkpoints"):
            material.update(checkpoints=[(c, _file(c["path"], True)) for c in job["checkpoints"]],
                            photos=job["photo_signature"])
        self.fingerprint = _digest(material)
        self.directory = Path(job["profiles_dir"]) / "Krea2-Resume" / self.fingerprint[:16]
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest = self.directory / "state.json"
        self.previous = None
        if self.manifest.is_file():
            try:
                f = json.loads(self.manifest.read_text(encoding="utf8"))
                if (f.get("state") == "incomplete" and f["fingerprint"] == self.fingerprint and
                        isinstance(f["generation"], str)):
                    self.previous = f["generation"]
            except (ValueError, OSError, KeyError, AttributeError):
                pass
        self.generation = self.previous or os.urandom(12).hex()
        self.hits = 0
        spec = job["auto"]
        user_scenes = spec["scenes"][:spec["audit_start"]]
        prompts = [s["prompt"] + (" | " + s["contrast"] if s["contrast"] else "")
                   for s in user_scenes if "reverse_of" not in s]
        self.setup = dict(size=job["size"], name=Path(job["lora"]).name, run=job.get("auto_run_id", ""),
                          prompts="\n".join(prompts), depth=spec["depth"], kind=spec["kind"],
                          subject=spec["subject"], vision=spec["vision"], two_way=spec["two_way"])
        if spec.get("benchmark"):
            self.setup["benchmark"] = True
            self.setup["benchmark_strength"] = spec.get("benchmark_strength")
        if spec["version"] == 4:
            self.setup["version"] = 4
            if spec.get("enhanced"):
                self.setup["enhanced"] = True
        if not self.setup["run"]:
            self.setup.update(lora=job["lora"], photos=job["baselines"], trigger=spec["trigger"],
                              strength=spec["strength"])
        self.state("incomplete")

    def state(self, value):
        entry = dict(generation=self.generation, state=value, fingerprint=self.fingerprint)
        if value == "incomplete":
            entry["setup"] = self.setup
        atomic(self.manifest, json.dumps(entry))

    def key(self, i, seed, plain, label, scale, blocks, baked):
        return _digest([self.fingerprint, i, seed, plain, label, scale, blocks, baked])

    def read(self, key):
        from PIL import Image
        if not self.previous:
            return None
        try:
            entry = json.loads((self.directory / (key[:20] + ".json")).read_text(encoding="utf8"))
            payload = entry["payload"]
            if (entry["checksum"] != _digest(payload) or payload["key"] != key
                    or payload["generation"] != self.generation):
                return None
            thumb = payload["thumb"]
            with Image.open(io.BytesIO(base64.b64decode(thumb, validate=True))) as image:
                if max(image.size) > 320:
                    return None
                image.verify()
            row = payload["row"]
            if not isinstance(row, dict) or not {"prompt", "margin", "similarity", "view", "background"} <= row.keys():
                return None
            if any(x is not None and not math.isfinite(x) for x in (row[k] for k in ("prompt", "margin", "similarity"))):
                return None
            self.hits += 1
            return row, thumb
        except (KeyError, ValueError, TypeError, OSError, AttributeError, SyntaxError):
            return None

    def save(self, key, row, thumb):
        payload = dict(generation=self.generation, key=key, row=row, thumb=thumb)
        atomic(self.directory / (key[:20] + ".json"), json.dumps(dict(payload=payload, checksum=_digest(payload))))
