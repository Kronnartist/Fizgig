"""Lightweight local checks. Suggestions never change a training folder or its sampling weights."""
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps


def mask_warning(path, size):
    try:
        with Image.open(path) as im:
            mask = ImageOps.exif_transpose(im)
            if mask.size != size:
                return "dimensions differ"
            pixels = mask.convert("L").resize((48, 48), Image.Resampling.BOX).tobytes()
    except (OSError, ValueError, Image.DecompressionBombError):
        return "unreadable"
    mass = sum(pixels)
    if mass < len(pixels) * 255 * .01:
        return "almost empty"
    if mass > len(pixels) * 255 * .98:
        return "almost solid"
    # Disconnected islands can also be hands or props. Flag them for review, never remove them.
    remaining = {i for i, x in enumerate(pixels) if x >= 128}
    parts = []
    while remaining:
        stack = [remaining.pop()]
        area = 0
        while stack:
            i = stack.pop()
            area += 1
            for j in (i-48, i+48, i-1, i+1):
                if j in remaining and abs(i % 48 - j % 48) <= 1:
                    remaining.remove(j)
                    stack.append(j)
        if area >= 14:
            parts.append(area)
    if len(parts) > 1:
        return "separate regions"
    return ""


def balance(rows):
    """Group repeats around each retained image. Prefer diverse single-face references."""
    eligible = sorted((r for r in rows if r.get("rank")), key=lambda r: r["rank"])
    groups = Counter(r.get("source", r["name"]) for r in rows)
    angles = Counter(r["tags"][1].split(",")[0] for r in eligible)
    refs, remaining = [], eligible.copy()
    for r in rows:
        r["group_size"] = groups[r.get("source", r["name"])]
    for r in eligible:
        count = angles[r["tags"][1].split(",")[0]]
        weight = (len(eligible) / (len(angles) * count)) ** .5
        r["weight_hint"] = round(min(1.5, max(.5, weight)), 2)
    while remaining and len(refs) < 3:
        def value(r):
            return (all(r["tags"][1].split(",")[0] != p["tags"][1].split(",")[0] for p in refs),
                    all(r["background_group"] != p["background_group"] for p in refs),
                    all(r["clothes_group"] != p["clothes_group"] for p in refs), -r["rank"])
        chosen = max(remaining, key=value)
        refs.append(chosen)
        remaining = [r for r in remaining if r.get("source", r["name"]) != chosen.get("source", chosen["name"])]
    missing = [v for v in ("front", "image left", "image right") if not angles[v]]
    held = []
    if len(eligible) >= 9 and len(refs) == 3:
        held = [r["name"] for r in rows if r.get("source", r["name"]) in {x["name"] for x in refs}]
    return dict(missing=missing, suggested=[r["name"] for r in refs], held=held, angles=dict(angles))


class CopyIndex:
    """Find very close full-frame matches in a bounded, deterministic local thumbnail index."""
    def __init__(self, folder, limit=512):
        import numpy as np
        from .lab import pictures
        files = [p for p in pictures(folder) if not p.is_symlink() and p.resolve().parent == Path(folder).resolve()]
        self.total = len(files)
        self.names, images = [], []
        if len(files) > limit:
            files = [files[round(i * (len(files)-1) / (limit-1))] for i in range(limit)]
        for path in files:
            try:
                with Image.open(path) as pic:
                    pic.draft("RGB", (128, 128))
                    images.append(self.tiny(ImageOps.exif_transpose(pic)))
                self.names.append(path.name)
            except (OSError, ValueError, Image.DecompressionBombError):
                continue
        self.images = np.stack(images) if images else None

    @staticmethod
    def tiny(pic):
        import numpy as np
        return np.asarray(pic.convert("RGB").resize((32, 32), Image.Resampling.BOX), dtype=np.float32) / 255.

    def match(self, pic):
        import numpy as np
        if self.images is None:
            return None
        dist = np.abs(self.images - self.tiny(pic)).mean(axis=(1, 2, 3))
        i = int(np.argmin(dist))
        return self.names[i] if dist[i] < .018 else None
