"""Opt-in Krea 2 monitoring. Only scheduled previews with numbered checkpoints are candidates."""
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from statistics import mean

from PIL import Image, ImageOps

from fizgig.dataset.masks import is_mask_file

log = logging.getLogger(__name__)
EXTRA_STRENGTHS = (0.50, 0.65, 0.80, 0.90, 1.20)
PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def pictures(folder):
    return sorted((p for p in Path(folder).iterdir() if p.suffix.lower() in PICTURES
                   and not is_mask_file(p) and p.is_file()),
                  key=lambda p: p.name.casefold())


def verdict(rows):
    """Compare only complete evaluations of the current prompt set. Failures break the stop streak."""
    if not rows or "balance" not in rows[-1]:
        return {}
    current = rows[-1]
    group = [r for r in rows if r.get("signature") == current["signature"] and "balance" in r]
    best = max(group, key=lambda r: r["balance"])
    tail = rows[-3:]
    decline = (current["epoch"] >= 6 and len(tail) == 3 and all(
        r.get("signature") == current["signature"] and r["epoch"] > best["epoch"]
        and r.get("balance", math.inf) <= best["balance"] - 0.015
        and (r["clip"] <= best["clip"] - 0.02 or r["face"] <= best["face"] - 0.04)
        for r in tail))
    return {"best": best["epoch"], "likeness": max(group, key=lambda r: r["face"])["epoch"],
            "adherence": max(group, key=lambda r: r["clip"])["epoch"], "declining": decline}


class Clip:
    def __init__(self):
        import open_clip
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "open_clip_model.safetensors",
                                  revision="1a25a446712ba5ee05982a381eed697ef9b435cf")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained=weights,
                                                                            device="cpu")
        self.model.eval()
        self.tokenize = open_clip.get_tokenizer("ViT-B-32")


class Scorer(Clip):
    """AdaFace ViT and OpenCLIP stay on CPU, outside the denoiser. No dataset images are uploaded."""
    def __init__(self, folder):
        from fizgig.face_utils import FaceEmbedder
        from fizgig.web.gallery_likeness import dataset_pick
        self.face = FaceEmbedder("adaface")
        chosen = dataset_pick(str(folder))
        candidates = [Path(folder) / name for name in chosen] if chosen else pictures(folder)[:24]
        self.references, self.names = [], []
        self.sources = []
        for p in candidates:
            v = self.face.embed(str(p))
            if v is not None:
                self.references.append(v)
                self.names.append(p.name)
                self.sources.append((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns))
            if len(self.references) == 3:
                break
        if not self.references:
            raise ValueError("No reference faces found. Pick three clear face photos in Samples.")
        super().__init__()

    def measure(self, paths, prompts):
        import torch
        faces, clips = [], []
        with torch.inference_mode():
            for path, prompt in zip(paths, prompts, strict=True):
                face = self.face.embed(str(path))
                if face is None:
                    raise ValueError(f"No face in {Path(path).name}. Use visible-face samples for identity scoring.")
                faces.append(mean(float(face @ ref) for ref in self.references))
                with Image.open(path) as photo:
                    x = self.preprocess(photo.convert("RGB")).unsqueeze(0)
                image = self.model.encode_image(x, normalize=True)
                text = self.model.encode_text(self.tokenize([prompt]), normalize=True)
                clips.append(float((image * text).sum()))
        a, b = mean(faces), mean(clips)
        if not math.isfinite(a + b):
            raise ValueError("Non-finite validation score")
        return {"face": a, "clip": b, "balance": 0.5 * a + b,
                "per_prompt": [{"face": f, "clip": c} for f, c in zip(faces, clips)]}


def comparison(raw, turbo, dest):
    """Label the two sources in the image itself, so a downloaded comparison stays readable."""
    from PIL import ImageDraw
    with Image.open(raw) as a, Image.open(turbo) as b:
        w, h = a.size
        sheet = Image.new("RGB", (2 * w, h + 32), "#121820")
        draw = ImageDraw.Draw(sheet)
        for i, (pic, label) in enumerate(((a, "RAW"), (b, "Turbo"))):
            sheet.paste(ImageOps.contain(pic, (w, h)), (i * w, 32))
            draw.text((i * w + 10, 8), label, fill="white")
        sheet.save(dest)


class Lab:
    def __init__(self, output, name, flags, folder, start, settings):
        self.directory = Path(output) / "krea2_lab" / name
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "report.json"
        self.folder, self.flags, self.scorer = folder, flags, None
        self.disabled = False
        self.stop = False
        self.report = {"name": name, "settings": settings, "profile": [], "checks": []}
        self._pending = None
        if "calibrate" in self.flags:
            self.report["calibration"] = {"status": "pending", "epochs": []}
        if start and self.path.exists():
            old = json.loads(self.path.read_text(encoding="utf8"))
            for key in ("profile", "checks"):
                self.report[key] = [r for r in old[key] if r["epoch"] <= start]
            self.report["references"] = old.get("references", [])
            self._rank()
        self.write()

    def write(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.report, allow_nan=False, indent=2), encoding="utf8")
        os.replace(tmp, self.path)

    def profile(self, epoch, seconds, steps, allocated, reserved):
        if "profile" in self.flags:
            self.report["profile"].append(dict(epoch=epoch, steps=steps, seconds=round(seconds, 3),
                                               ms=round(1000 * seconds / max(steps, 1), 2),
                                               allocated=round(allocated / 2**30, 2), reserved=round(reserved / 2**30, 2)))
            self.write()

    def _rank(self):
        """Keep existing single-preview report keys for older clients and sweep comparisons."""
        rows = self.report["checks"]
        primary = verdict(rows)
        if not primary:
            self.report["declining"] = False
            previous = next((r for r in reversed(rows) if "balance" in r), None)
            if previous and previous.get("signature") != rows[-1].get("signature"):
                for key in ("best", "likeness", "adherence"):
                    self.report.pop(key, None)
        self.report.update(primary)
        if not rows or "signature" not in rows[-1]:
            return
        signature = rows[-1]["signature"]
        modes, calibrated = {}, {}
        for mode in ("raw", "turbo"):
            history = [dict(epoch=r["epoch"], signature=r.get("signature"), **r.get("modes", {}).get(mode, {}))
                       for r in rows]
            successful = [r for r in history if r["signature"] == signature and "balance" in r]
            if not successful:
                continue
            # A skipped measurement must break a decline streak, but the previous pick is still useful.
            modes[mode] = verdict(history) or {**verdict(successful), "declining": False}
            selected = self.report.get("calibration", {}).get("completed", [])
            points = [dict(epoch=r["epoch"], **point) for r in rows
                      if r.get("signature") == signature and r["epoch"] in selected
                      for point in r.get("grid", {}).get(mode, []) if "face" in point]
            if points:
                calibrated[mode] = max(points, key=lambda p: (p["face"], p["clip"]))
        self.report.update(modes=modes, calibrated=calibrated,
                           divergent=len({m["best"] for m in modes.values()}) > 1)
        if "pair" in self.flags:
            # A mode still improving should never lose future checkpoints to the other one's early stop.
            self.report["declining"] = len(modes) == 2 and all(m["declining"] for m in modes.values())

    def finish(self, net):
        """Run only after the final checkpoint and any requested resume state have been saved."""
        if "calibrate" not in self.flags:
            return
        state = self.report["calibration"]
        if not self._pending:
            state.update(status="skipped", reason="No paired validation with a fixed recipe.")
            self.write()
            return
        signature, prompts, render = self._pending
        output = self.directory.parent.parent
        candidates = []
        for row in self.report["checks"]:
            if row.get("signature") != signature:
                continue
            modes = row.get("modes", {})
            if not all("face" in modes.get(mode, {}) for mode in ("raw", "turbo")):
                continue
            path = output / f"{self.report['name']}-{row['epoch']:06d}.safetensors"
            if path.is_file():
                face = mean(modes[m]["face"] for m in ("raw", "turbo"))
                clip = mean(modes[m]["clip"] for m in ("raw", "turbo"))
                candidates.append((face, clip, row, path))
        picks = sorted(candidates, key=lambda c: (c[0], c[1]), reverse=True)[:3]
        if not picks:
            state.update(status="skipped", reason="No saved checkpoints scored in both modes for this recipe.")
            self.write()
            return

        state.update(status="running", epochs=[row["epoch"] for _, _, row, _ in picks], completed=[])
        log.info("[Krea 2 Lab] training saved. Post-training strength sweep for epochs %s", state["epochs"])
        self.write()
        for index, (_, _, row, path) in enumerate(picks, 1):
            epoch = row["epoch"]
            log.info("[Krea 2 Lab] calibration %d/%d: epoch %d", index, len(picks), epoch)
            state.update(current=epoch)
            self.write()
            try:
                # A resumed run can already have complete grids from an earlier finish.
                if not all({p["strength"] for p in row.get("grid", {}).get(mode, []) if "face" in p}
                           == {1., *EXTRA_STRENGTHS} for mode in ("raw", "turbo")):
                    expected = len(net.trainable_modules())
                    if not expected or net.load_trainable(str(path)) != expected:
                        raise ValueError("Checkpoint does not match all trained layers")
                    self._calibrate(row, prompts, render)
                state["completed"].append(epoch)
            except Exception as exc:
                row["grid_errors"] = {"checkpoint": str(exc)[:240]}
                log.warning("[Krea 2 Lab] cannot calibrate epoch %d: %s", epoch, exc)
            self._rank()
            self.write()
        state.pop("current", None)
        state.pop("mode", None)
        state["status"] = "partial" if any(r.get("grid_errors") or any(
            "error" in p for points in r.get("grid", {}).values() for p in points)
            for _, _, r, _ in picks) else "complete"
        self.write()
        log.info("[Krea 2 Lab] post-training calibration %s", state["status"])

    def _calibrate(self, row, prompts, render):
        """Run the extra strengths on the saved adapter. Keep the original 1.0 scores."""
        extra = EXTRA_STRENGTHS
        row.pop("grid_errors", None)
        row["grid"] = {}
        for mode in ("raw", "turbo"):
            self.report["calibration"]["mode"] = mode
            self.write()
            points = row["grid"][mode] = [dict(strength=1.0, **row["modes"][mode])]
            try:
                log.info("[Krea 2 Lab] testing %s strengths at epoch %d", mode, row["epoch"])
                rendered = render(self.directory, mode, extra, row["epoch"])
                if len(rendered) != len(extra) * len(prompts):
                    raise ValueError("Unexpected number of calibration images")
                for i, strength in enumerate(extra):
                    paths = rendered[i::len(extra)]
                    point = dict(strength=strength, images=[Path(p).name for p in paths])
                    try:
                        point.update(self.scorer.measure(paths, prompts))
                    except Exception as exc:
                        point["error"] = str(exc)[:240]
                    points.append(point)
            except Exception as exc:
                row.setdefault("grid_errors", {})[mode] = str(exc)[:240]
                log.warning("[Krea 2 Lab] %s strength sweep failed: %s", mode, exc)
            points.sort(key=lambda p: p["strength"])

    def evaluate(self, epoch, paths, prompts, recipe, turbo, raw_render):
        """Keep RAW and Turbo failures independent and leave training running after a missed check."""
        self._pending = None
        primary = "turbo" if turbo else "raw"
        candidates = {primary: paths}
        row = {"epoch": epoch, "recipe": recipe, "modes": {}}
        self.report["checks"].append(row)
        self.stop = False
        if "pair" in self.flags:
            try:
                if not turbo:
                    raise ValueError("Enable the official Turbo LoRA for the Samples preview.")
                raw = raw_render(self.directory)
                candidates["raw"] = raw if isinstance(raw, (list, tuple)) else [raw]
                dest = self.directory / f"pair-{epoch:06d}.png"
                comparison(candidates["raw"][0], paths[0], dest)
                row["pair"] = dest.name
            except Exception as e:
                row["pair_error"] = str(e)[:240]
                log.warning("[Krea 2 Lab] comparison skipped: %s", e)
        if "score" in self.flags and not self.disabled:
            try:
                if self.scorer is None:
                    import torch
                    with torch.random.fork_rng(devices=[]):
                        self.scorer = Scorer(self.folder)
                self.report["references"] = self.scorer.names
                sig = json.dumps([recipe, prompts, self.scorer.sources], sort_keys=True)
                row["signature"] = hashlib.sha256(sig.encode()).hexdigest()[:16]
                for mode, images in candidates.items():
                    try:
                        scores = self.scorer.measure(images, prompts)
                        row["modes"][mode] = scores
                        if mode == primary:
                            row.update(scores)
                        log.info("[Krea 2 Lab] epoch %d %s: face %.3f, CLIP %.3f, balance %.3f",
                                 epoch, mode, scores["face"], scores["clip"], scores["balance"])
                    except Exception as exc:
                        row["score_error" if mode == primary else "raw_error"] = str(exc)[:240]
                        log.warning("[Krea 2 Lab] %s scoring skipped: %s", mode, exc)
                self._rank()
                if "calibrate" in self.flags and turbo:
                    self._pending = row["signature"], list(prompts), raw_render
                if self.report.get("declining") and "balance" in row:
                    log.warning("[Krea 2 Lab] sustained decline, possible overtraining")
                    self.stop = "stop" in self.flags
            except Exception as e:
                row["score_error"] = str(e)[:240]
                self.disabled = self.scorer is None
                log.warning("[Krea 2 Lab] scoring %s: %s", "disabled" if self.disabled else "skipped", e)
        self.write()
