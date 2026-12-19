"""Opt-in Krea 2 monitoring. Only scheduled previews with numbered checkpoints are candidates."""
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from statistics import mean

from PIL import Image, ImageOps

log = logging.getLogger(__name__)
PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def pictures(folder):
    return sorted((p for p in Path(folder).iterdir() if p.suffix.lower() in PICTURES and p.is_file()),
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


class Scorer:
    """AdaFace ViT and OpenCLIP stay on CPU, outside the denoiser. No dataset images are uploaded."""
    def __init__(self, folder):
        import open_clip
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
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "open_clip_model.safetensors",
                                  revision="1a25a446712ba5ee05982a381eed697ef9b435cf")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained=weights,
                                                                            device="cpu")
        self.model.eval()
        self.tokenize = open_clip.get_tokenizer("ViT-B-32")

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
        if start and self.path.exists():
            old = json.loads(self.path.read_text(encoding="utf8"))
            for key in ("profile", "checks"):
                self.report[key] = [r for r in old[key] if r["epoch"] <= start]
            self.report["references"] = old.get("references", [])
            self.report.update(verdict(self.report["checks"]))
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

    def evaluate(self, epoch, paths, prompts, recipe, turbo, raw_render):
        """A failed pair or scorer must not switch off the normal previews or stop training."""
        row = {"epoch": epoch, "recipe": recipe}
        self.report["checks"].append(row)
        self.stop = False
        if "pair" in self.flags:
            try:
                if not turbo:
                    raise ValueError("Enable the official Turbo LoRA for the Samples preview.")
                raw = raw_render(self.directory)
                dest = self.directory / f"pair-{epoch:06d}.png"
                comparison(raw, paths[0], dest)
                row["pair"] = dest.name
            except Exception as e:
                row["pair_error"] = str(e)[:240]
                log.warning("[Krea 2 Lab] comparison skipped: %s", e)
        if "score" in self.flags and not self.disabled:
            try:
                if self.scorer is None:
                    import torch
                    # Constructing the CPU model must not advance the trainer's torch RNG.
                    with torch.random.fork_rng(devices=[]):
                        self.scorer = Scorer(self.folder)
                self.report["references"] = self.scorer.names
                sig = json.dumps([recipe, prompts, self.scorer.sources], sort_keys=True)
                row["signature"] = hashlib.sha256(sig.encode()).hexdigest()[:16]
                row.update(self.scorer.measure(paths, prompts))
                self.report.update(verdict(self.report["checks"]))
                log.info("[Krea 2 Lab] epoch %d: face %.3f, CLIP %.3f, balance %.3f. Best epoch %d",
                         epoch, row["face"], row["clip"], row["balance"], self.report["best"])
                if self.report["declining"]:
                    log.warning("[Krea 2 Lab] sustained decline, possible overtraining")
                    self.stop = "stop" in self.flags
            except Exception as e:
                row["score_error"] = str(e)[:240]
                self.disabled = self.scorer is None
                log.warning("[Krea 2 Lab] scoring %s: %s", "disabled" if self.disabled else "skipped", e)
        self.write()
