"""Local, single-subject photo review. Only review labels and scores leave the scanner."""
from collections import Counter
from pathlib import Path
import threading

from PIL import Image, ImageOps

from fizgig.krea2.lab import Clip, pictures

_scan = threading.Lock()

# OpenCLIP zero-shot labels are suggestions. They should never decide which files to remove.
_GROUPS = {
    "expression": ["neutral expression", "smiling", "laughing", "serious expression", "surprised expression"],
    "pose": ["standing", "sitting", "lying down", "walking or running", "posing with hands near the face"],
    "makeup": ["no makeup", "heavy makeup"],
    "skin": ["natural detailed skin texture", "airbrushed smooth skin with a beauty filter"],
}


def _quality(photo, face_box):
    """Measure soft detail on the subject and grid discontinuities on the native pixel grid."""
    import cv2
    import numpy as np
    flags = []
    gray = photo.convert("L")
    w, h = gray.size
    x, y = max(0, (w - 1024) // 16 * 8), max(0, (h - 1024) // 16 * 8)
    pixels = np.asarray(gray.crop((x, y, min(w, x + 1024), min(h, y + 1024))), dtype=np.float32)
    if min(w, h) >= 64:
        for a in (pixels, pixels.T):
            edges = np.abs(np.diff(a, axis=1))
            if edges[:, 7::8].mean() > 1.7 * edges.mean() + 1:
                flags.append("Possible compression blocks")
                break
        # Pixel replication and interpolation leave weak or regularly spaced gradients.
        dx = np.abs(np.diff(pixels, axis=1))
        odd, even = dx[:, 1::2].mean(), dx[:, ::2].mean()
        if max(odd, even) > 2.5 * min(odd, even) + 1:
            flags.append("Possible upscale")
    detail = gray.crop(face_box) if face_box else gray
    if min(detail.size) < 80:
        flags.append("Little native face detail" if face_box else "Small image")
    detail.thumbnail((384, 384))
    sharpness = cv2.Laplacian(np.asarray(detail), cv2.CV_32F).var()
    if sharpness < 45:
        flags.append("Soft focus or low texture")
    return flags, min(1., float(sharpness) / 250)


def _regions(photo, faces, pad):
    import numpy as np
    w, h = photo.size
    box = clothes = None
    angle, framing = "unknown", "unknown"
    if faces:
        f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        x, y, r, b = (int(n) for n in f.bbox - np.tile(pad, 2))
        x, y, r, b = max(x, 0), max(y, 0), min(w, r), min(h, b)
        if r > x and b > y:
            box = (x, y, r, b)
            ratio = (b - y) / h
            framing = "close" if ratio > .36 else "medium" if ratio > .18 else "distant"
            if h - b > (b - y) * .4:
                clothes = photo.crop((max(0, x - (r - x) // 2), b, min(w, r + (r - x) // 2),
                                      min(h, b + (b - y) * 2)))
        if f.kps is not None:
            left, right, nose = f.kps[:3]
            eyes = right - left
            turn = float((nose - (right + left) / 2) @ eyes / max(1, eyes @ eyes))
            angle = "image left" if turn < -.17 else "image right" if turn > .17 else "front"
            if abs(eyes[1]) > .23 * abs(eyes[0]):
                angle += ", tilted"
    # Two outer strips reduce the contribution of the central subject to the background descriptor.
    edge = max(1, w // 5)
    background = Image.new("RGB", (edge * 2, h))
    background.paste(photo.crop((0, 0, edge, h)))
    background.paste(photo.crop((w - edge, 0, w, h)), (edge, 0))
    return box, clothes, background, angle, framing


class Scanner(Clip):
    def __init__(self):
        import torch
        from fizgig.face_utils import FaceEmbedder, InsightFaceBackend
        self.face = FaceEmbedder("adaface")
        self.detector = InsightFaceBackend(modules=("detection",))
        if not self.face.available:
            raise ImportError("AdaFace requires InsightFace, ONNX Runtime and PyTorch.")
        super().__init__()
        with torch.inference_mode():
            self.labels = {k: self.model.encode_text(self.tokenize(["a photo of a person, " + s for s in group]),
                                                    normalize=True).numpy() for k, group in _GROUPS.items()}

    def describe(self, photo):
        import numpy as np
        import torch
        bgr = np.ascontiguousarray(np.asarray(photo)[:, :, ::-1])
        faces, pad = self.detector.raw_faces(bgr)
        box, clothes, bg, angle, framing = _regions(photo, faces, pad)
        face = self.face.embed_bgr(bgr)[0] if faces else None
        flags, detail = _quality(photo, box)
        crops = [photo, photo.crop(box) if box else photo, bg]
        if clothes:
            crops.append(clothes)
        with torch.inference_mode():
            batch = torch.stack([self.preprocess(c) for c in crops])
            features = self.model.encode_image(batch, normalize=True).numpy()
        scores = {k: labels @ features[0 if k == "pose" else 1] for k, labels in self.labels.items()}
        if face is None:
            flags.append("No clear face")
        elif len(faces) > 1:
            flags.append("Multiple faces")
        if box and scores["makeup"][1] - scores["makeup"][0] > .025:
            flags.append("Possible heavy makeup")
        if box and detail < .8 and scores["skin"][1] - scores["skin"][0] > .035:
            flags.append("Possible smoothing or filter")
        tags = [framing, angle, _GROUPS["expression"][scores["expression"].argmax()] if box else "unknown",
                _GROUPS["pose"][scores["pose"].argmax()] if framing != "close" else "portrait"]
        return dict(flags=flags, tags=tags, detail=detail, face=face, count=len(faces), box=box,
                    image=features[0], clothes=features[3] if clothes else None, background=features[2],
                    tiny=np.asarray(photo.convert("L").resize((24, 24)), dtype=np.float32))


def rank(items, picks):
    """Prefer a saved reference set, otherwise the single face with most support in the folder."""
    import numpy as np
    singles = [r for r in items if r["face"] is not None and r["count"] == 1]
    refs = [r for r in singles if r["name"] in picks]
    if not refs and singles:
        vectors = np.stack([r["face"] for r in singles])
        refs = [max(singles, key=lambda r: int(np.sum(vectors @ r["face"] >= .36)))]
    for r in items:
        r["eligible"] = r["count"] == 1 and r["face"] is not None
        if refs and r["face"] is not None:
            r["identity"] = round(max(float(r["face"] @ ref["face"]) for ref in refs), 3)
            if r["identity"] < .30:
                r["flags"].append("Check identity")
                r["eligible"] = False
        r["quality"] = r["detail"] - .18 * len(r["flags"])
    unique = []
    for r in sorted(items, key=lambda r: (r["eligible"], r["quality"]), reverse=True):
        for other in unique:
            similarity = r["image"] @ other["image"]
            if similarity >= .997 or (similarity > .95 and np.abs(r["tiny"] - other["tiny"]).mean() < 14):
                r["source"] = other["name"]
                r["flags"].append("Similar to " + other["name"])
                r["eligible"] = False
                break
        else:
            unique.append(r)
        for key in ("clothes", "background"):
            r[key + "_group"] = r["name"]
            if r[key] is None:
                continue
            for other in unique:
                if other is not r and other[key] is not None and r[key] @ other[key] > .935:
                    r[key + "_group"] = other[key + "_group"]
                    r["flags"].append("Similar " + key + " to " + other["name"])
                    break
    # Pick a good first frame, then reward underrepresented tags and settings.
    remaining = [r for r in items if r["eligible"]]
    counts = Counter()

    def features(r):
        return enumerate([*r["tags"], r["clothes_group"], r["background_group"]])

    def priority(r):
        return r["quality"] + sum(.6 / (1 + counts[k]) for k in features(r))

    for index in range(len(remaining)):
        best = max(range(len(remaining)), key=lambda i: priority(remaining[i]))
        r = remaining.pop(best)
        r["rank"] = index + 1
        counts.update(features(r))
    return [r["name"] for r in refs]


def review(folder):
    from fizgig.web.gallery_likeness import dataset_pick
    if not folder or not Path(folder).is_dir():
        raise ValueError("Choose the photo folder on Start.")
    paths = pictures(folder)
    if not paths:
        raise ValueError("No photos at the top of this folder.")
    if not _scan.acquire(blocking=False):
        raise ValueError("A photo review is already running.")
    try:
        scanner = Scanner()
        from fizgig.dataset.masks import folder_names, mask_for
        from .smart_identity import face_mask
        names = folder_names(folder)
        rows, errors = [], []
        for p in paths:
            try:
                with Image.open(p) as im:
                    generated = any(k in im.info for k in ("prompt", "workflow", "parameters"))
                    photo = ImageOps.exif_transpose(im).convert("RGB")
                info = scanner.describe(photo)
                info["generation_hint"] = generated
                if info["count"] == 1:
                    warning = face_mask(mask_for(p, names), photo.size, info.pop("box", None))
                    if warning:
                        info["flags"].append(warning)
                rows.append(dict(name=p.name, path=str(p), mp=photo.width*photo.height / 1e6, **info))
            except (OSError, ValueError, Image.DecompressionBombError) as e:
                errors.append({"name": p.name, "error": str(e)[:150]})
        refs = rank(rows, dataset_pick(folder))
        from .dataset_review import balance
        advice = balance(rows)
        for row in rows:
            if row["generation_hint"]:
                row["flags"].append("Generation metadata present · verify source")
        keys = ("name", "path", "flags", "tags", "identity", "rank", "group_size", "weight_hint", "source",
                "mp", "clothes_group", "background_group")
        return {"rows": [{k: r[k] for k in keys if k in r} for r in rows], "errors": errors, "references": refs, "advice": advice}
    except (ImportError, RuntimeError, OSError) as exc:
        raise ValueError(f"Could not run local photo review. Check the face and OpenCLIP models. {exc}") from exc
    finally:
        _scan.release()
