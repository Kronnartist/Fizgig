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
from fizgig.krea2 import intelligence as iq
from fizgig.krea2.identity import face_view, tradeoff, view_scores

log = logging.getLogger(__name__)
EXTRA_STRENGTHS = (0.50, 0.65, 0.80, 0.90, 1.20)
TURBO_STRENGTHS = (0.65, 0.90, 1.20)
REFINE = {0.65: (0.50, 0.80), 0.90: (0.80, 0.95), 1.00: (0.95, 1.10), 1.20: (1.10,)}
PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def pictures(folder):
    return sorted((p for p in Path(folder).iterdir() if p.suffix.lower() in PICTURES
                   and not is_mask_file(p) and p.is_file()),
                  key=lambda p: p.name.casefold())


def checked_references(folder, names):
    """Only accept three distinct top-level dataset photos. Never resolve paths from a form."""
    if (not isinstance(names, list) or len(names) != 3 or not all(isinstance(n, str) for n in names)
            or len(set(names)) != 3):
        raise ValueError("Choose three different Krea 2 reference photos.")
    available = {p.name for p in pictures(folder) if not p.is_symlink()}
    if not available.issuperset(names):
        raise ValueError("Reference photos changed. Run Set up for best identity again.")
    return names


def verdict(rows, identity_first=False):
    """Compare only complete evaluations of the current prompt set. Failures break the stop streak."""
    if not rows or "balance" not in rows[-1]:
        return {}
    current = rows[-1]
    group = [r for r in rows if r.get("signature") == current["signature"] and "balance" in r]
    balanced = max(group, key=lambda r: r["balance"])
    closest = max(group, key=lambda r: (r["face"], r["clip"]))
    best = closest if identity_first else balanced
    tail = rows[-3:]

    def worse(r):
        if r.get("signature") != current["signature"] or "balance" not in r or r["epoch"] <= best["epoch"]:
            return False
        face_drop = r["face"] <= best["face"] - .04
        if identity_first:
            return face_drop
        return r["balance"] <= best["balance"] - .015 and (r["clip"] <= best["clip"] - .02 or face_drop)

    decline = current["epoch"] >= 6 and len(tail) == 3 and all(map(worse, tail))
    result = {"best": best["epoch"], "likeness": closest["epoch"],
              "adherence": max(group, key=lambda r: r["clip"])["epoch"], "declining": decline}
    if identity_first:
        result["balanced"] = balanced["epoch"]
    return result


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
        self.text_features = {}


class Scorer(Clip):
    """AdaFace ViT and OpenCLIP stay on CPU, outside the denoiser. No dataset images are uploaded."""
    def __init__(self, folder, references=None):
        from fizgig.face_utils import FaceEmbedder
        from fizgig.web.gallery_likeness import dataset_pick
        self.face = FaceEmbedder("adaface")
        chosen = checked_references(folder, references) if references is not None else dataset_pick(str(folder))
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
        import numpy as np
        import torch
        samples, points = [], []
        def small(photo):
            return np.asarray(photo.convert("RGB").resize((32, 32), Image.Resampling.BOX), dtype=np.float32) / 255
        if not hasattr(self, "_thumbnails"):
            self._thumbnails = []
            for filename, _, _ in getattr(self, "sources", ()):
                with Image.open(filename) as ref:
                    self._thumbnails.append(small(ImageOps.exif_transpose(ref)))
        with torch.inference_mode():
            for index, (path, prompt) in enumerate(zip(paths, prompts, strict=True), 1):
                with Image.open(path) as photo:
                    rgb = ImageOps.exif_transpose(photo).convert("RGB")
                    face, details = self.face.embed_with_landmarks(rgb)
                    if face is None:
                        raise ValueError(f"Prompt {index}: no usable face in {Path(path).name}.")
                    if details["count"] != 1:
                        raise ValueError(f"Prompt {index}: found {details['count']} faces. Use a single subject.")
                    samples.append(small(rgb))
                    x = self.preprocess(rgb).unsqueeze(0)
                image = self.model.encode_image(x, normalize=True)
                if prompt not in self.text_features:
                    if len(self.text_features) >= 64:
                        self.text_features.pop(next(iter(self.text_features)))
                    sections = iq.clip_sections(prompt, self.tokenize) if getattr(self, "protected", False) else [prompt]
                    self.text_features[prompt] = self.model.encode_text(self.tokenize(sections), normalize=True)
                similarities = (image * self.text_features[prompt]).sum(dim=-1)
                points.append({"face": mean(float(face @ ref) for ref in self.references),
                               "clip": float(similarities.mean()), "sections": int(similarities.numel()),
                               "view": face_view(details.get("landmarks"))})
        a, b = mean(p["face"] for p in points), mean(p["clip"] for p in points)
        if not math.isfinite(a + b):
            raise ValueError("Non-finite validation score")
        return {"face": a, "clip": b, "balance": 0.5 * a + b,
                "per_prompt": points, "views": view_scores(points),
                "repeat_warning": iq.repeated(samples, self._thumbnails)}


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
    def __init__(self, output, name, flags, folder, start, settings, raw_every=None, identity_first=False,
                 trigger="", references=None):
        self.identity_first = identity_first
        self.smart, self.trigger = "smart" in flags, trigger
        # Old CLI launches omit the interval and keep the full paired sweep.
        self.raw_every = raw_every if "pair" in flags else None
        self.turbo_first = self.raw_every is not None
        self.sweep_modes = ("turbo",) if self.turbo_first else ("raw", "turbo")
        self.strengths = TURBO_STRENGTHS if self.turbo_first else EXTRA_STRENGTHS
        self.directory = Path(output) / "krea2_lab" / name
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "report.json"
        self.folder, self.flags, self.scorer = folder, flags, None
        self.references = references
        self.disabled = False
        self.stop = False
        self.report = {"name": name, "settings": settings, "profile": [], "checks": []}
        self.report["objective"] = "protected" if self.smart else "identity" if identity_first else "balance"
        if "pair" in flags:
            self.report["raw_every"] = self.raw_every
        self._pending = None
        if "calibrate" in self.flags:
            self.report["calibration"] = {"status": "pending", "epochs": [],
                                          "strengths": sorted((1., *self.strengths))}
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
        primary = verdict(rows, self.identity_first)
        if not primary:
            self.report["declining"] = False
            previous = next((r for r in reversed(rows) if "balance" in r), None)
            if previous and previous.get("signature") != rows[-1].get("signature"):
                for key in ("best", "likeness", "adherence", "balanced"):
                    self.report.pop(key, None)
        self.report.update(primary)
        if not rows or "signature" not in rows[-1]:
            self.report.update(health={}, modes={}, calibrated={}, divergent=False)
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
            modes[mode] = verdict(history, self.identity_first) or {
                **verdict(successful, self.identity_first), "declining": False}
            if warning := tradeoff(history):
                modes[mode]["tradeoff"] = warning
            if mode not in self.sweep_modes:
                continue
            sweep = self.report.get("calibration", {})
            points = [dict(epoch=r["epoch"], **point) for r in rows
                      if r.get("signature") == signature and r["epoch"] in sweep.get("completed", [])
                      for point in r.get("grid", {}).get(mode, [])
                      if "face" in point and point["strength"] in self._tested(r["epoch"])]
            if points:
                if self.smart:
                    winner = iq.calibrated(points)
                    if winner:
                        calibrated[mode] = winner
                else:
                    calibrated[mode] = max(points, key=lambda p: (p["face"], p["clip"]))
        signals = {mode: iq.health(rows, mode) for mode in modes}
        self.report["health"] = signals
        if self.smart:
            for mode, signal in signals.items():
                if signal:
                    modes[mode].update(best=signal["recommended"], declining=signal["declining"])
            active = modes.get("turbo") or modes.get("raw")
            if active:
                self.report.update(best=active["best"], declining=active["declining"])
        self.report.update(modes=modes, calibrated=calibrated,
                           divergent=len({m["best"] for m in modes.values()}) > 1)
        if self.turbo_first:
            self.report["declining"] = modes.get("turbo", {}).get("declining", False)
        elif "pair" in self.flags:
            # A mode still improving should never lose future checkpoints to the other one's early stop.
            self.report["declining"] = len(modes) == 2 and all(m["declining"] for m in modes.values())

    def _tested(self, epoch):
        # Resumed checkpoints can hold measurements from a different sweep strategy.
        refine = self.report["calibration"].get("refine", {})
        extra = refine["strengths"] if refine.get("epoch") == epoch else ()
        return (1., *self.strengths, *extra)

    def finish(self, net):
        """Run only after the final checkpoint and any requested resume state have been saved."""
        if "calibrate" not in self.flags:
            return
        state = self.report["calibration"]
        if not self._pending:
            state.update(status="skipped", reason="No Turbo validation with a fixed recipe.")
            self.write()
            return
        signature, prompts, render = self._pending
        output = self.directory.parent.parent
        candidates = []
        for row in self.report["checks"]:
            if row.get("signature") != signature:
                continue
            modes = row.get("modes", {})
            if not all("face" in modes.get(mode, {}) for mode in self.sweep_modes):
                continue
            path = output / f"{self.report['name']}-{row['epoch']:06d}.safetensors"
            if path.is_file():
                face = mean(modes[m]["face"] for m in self.sweep_modes)
                clip = mean(modes[m]["clip"] for m in self.sweep_modes)
                candidates.append((face, clip, row, path))
        if self.smart:
            points = [iq.joint(r["epoch"], [r["modes"][m] for m in self.sweep_modes])
                      for _, _, r, _ in candidates]
            state["shortlist"] = iq.shortlist(points)
            by_epoch = {p[2]["epoch"]: p for p in candidates}
            picks = [by_epoch[p["epoch"]] for p in state["shortlist"]]
        else:
            picks = sorted(candidates, key=lambda c: (c[0], c[1]), reverse=True)[:3]
        if not picks:
            state.update(status="skipped", reason="No saved checkpoints with the required scores for this recipe.")
            self.write()
            return

        state.pop("refine", None)
        state.update(status="running", epochs=[row["epoch"] for _, _, row, _ in picks], completed=[])
        log.info("[Krea 2 Lab] training saved. Post-training strength sweep for epochs %s", state["epochs"])
        self.write()
        complete = True
        for index, (_, _, row, path) in enumerate(picks, 1):
            epoch = row["epoch"]
            log.info("[Krea 2 Lab] calibration %d/%d: epoch %d", index, len(picks), epoch)
            row.pop("grid_errors", None)
            if self._calibrate(net, path, row, prompts, render, self.strengths):
                state["completed"].append(epoch)
            if row.get("grid_errors") or epoch not in state["completed"]:
                complete = False
            self._rank()
            self.write()

        # Compare the same four strengths on every candidate before refining just the winner.
        winner = self.report.get("calibrated", {}).get("turbo")
        if self.turbo_first and winner:
            epoch = winner["epoch"]
            extra = REFINE[winner["strength"]]
            state["refine"] = {"epoch": epoch, "strengths": list(extra)}
            _, _, row, path = next(p for p in picks if p[2]["epoch"] == epoch)
            log.info("[Krea 2 Lab] refining epoch %d near %.2f", epoch, winner["strength"])
            if not self._calibrate(net, path, row, prompts, render, extra) or row.get("grid_errors"):
                complete = False
            self._rank()
        state.pop("current", None)
        state.pop("mode", None)
        state["status"] = "complete" if complete else "partial"
        self.write()
        log.info("[Krea 2 Lab] post-training calibration %s", state["status"])

    def _calibrate(self, net, path, row, prompts, render, strengths):
        """Load at most once per pass. Reuse valid points and retry missing or failed ones."""
        state = self.report["calibration"]
        state.update(current=row["epoch"])
        state.pop("mode", None)
        self.write()
        loaded = False
        for mode in self.sweep_modes:
            cached = {p["strength"]: p for p in row.get("grid", {}).get(mode, [])
                      if "face" in p or p["strength"] not in strengths}
            cached[1.] = dict(strength=1., **row["modes"][mode])
            extra = tuple(s for s in strengths if s not in cached)
            if extra and not loaded:
                try:
                    expected = len(net.trainable_modules())
                    if not expected or net.load_trainable(str(path)) != expected:
                        raise ValueError("Checkpoint does not match all trained layers")
                    loaded = True
                except Exception as exc:
                    row.setdefault("grid_errors", {})["checkpoint"] = str(exc)[:240]
                    log.warning("[Krea 2 Lab] cannot load epoch %d: %s", row["epoch"], exc)
                    return False
            points = row.setdefault("grid", {})[mode] = list(cached.values())
            if not extra:
                continue
            state["mode"] = mode
            self.write()
            try:
                log.info("[Krea 2 Lab] testing %s strengths %s at epoch %d", mode, extra, row["epoch"])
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
                        row.setdefault("grid_errors", {})[mode] = "Some strengths could not be scored."
                    points.append(point)
            except Exception as exc:
                row.setdefault("grid_errors", {})[mode] = str(exc)[:240]
                log.warning("[Krea 2 Lab] %s strength sweep failed: %s", mode, exc)
            points.sort(key=lambda p: p["strength"])
        if self.smart:
            for mode in self.sweep_modes:
                for point in row.get("grid", {}).get(mode, []):
                    if "face" in point:
                        point["guard"] = iq.strength_check(row["modes"][mode], point)
        return True

    def evaluate(self, epoch, paths, prompts, recipe, turbo, raw_render):
        """Keep RAW and Turbo failures independent and leave training running after a missed check."""
        self._pending = None
        primary = "turbo" if turbo else "raw"
        candidates = {primary: paths}
        row = {"epoch": epoch, "recipe": recipe, "modes": {},
               "preview_files": [Path(p).name for p in paths if isinstance(p, (str, Path))]}
        self.report["checks"].append(row)
        self.stop = False
        if self.turbo_first and not turbo:
            # A live preview override can turn off Turbo after launch.
            row["pair_error"] = "Turbo is off in Samples. Skipped Turbo validation."
            self.report["declining"] = False
            self.write()
            return
        if self.turbo_first:
            # Count saved checks of this recipe, including those before a resume. Epoch
            # modulus would skip RAW entirely for some save and preview schedules.
            check = sum(r.get("recipe") == recipe for r in self.report["checks"])
            row["check"] = check
            row["raw_due"] = bool(self.raw_every and check % self.raw_every == 0)
            log.info("[Krea 2 Lab] check %d: %s", check, "Turbo + RAW" if row["raw_due"] else "Turbo only")
        if "pair" in self.flags and row.get("raw_due", True):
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
                        self.scorer = Scorer(self.folder, self.references) if self.references else Scorer(self.folder)
                        self.scorer.protected = self.smart
                self.report["references"] = self.scorer.names
                if self.smart:
                    prompts = [iq.scoring_text(text, self.trigger) for text in prompts]
                    if not all(prompts):
                        raise ValueError("Add a description beyond the trigger in every scored prompt.")
                    row["scoring_text"] = prompts
                sig = json.dumps([recipe, prompts, self.scorer.sources] + (["protected-2"] if self.smart else []),
                                 sort_keys=True)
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
                    log.warning("[Krea 2 Lab] sustained decline in %s", self.report["objective"])
                    self.stop = "stop" in self.flags
            except Exception as e:
                row["score_error"] = str(e)[:240]
                self.disabled = self.scorer is None
                log.warning("[Krea 2 Lab] scoring %s: %s", "disabled" if self.disabled else "skipped", e)
        self.write()
