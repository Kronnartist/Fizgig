"""Krea 2 identity diagnostics. These are descriptive signals, never a pose or identity classifier."""
import math
from statistics import mean


def face_view(landmarks):
    """Coarse view from nose displacement along the eye axis. Invariant to scale and roll."""
    if landmarks is None or len(landmarks) < 3:
        return "unknown"
    (x1, y1), (x2, y2), (x, y) = (map(float, point[:2]) for point in landmarks[:3])
    dx, dy = x2 - x1, y2 - y1
    span = dx * dx + dy * dy
    if span < 1 or not math.isfinite(span):
        return "unknown"
    offset = abs(((x - x1) * dx + (y - y1) * dy) / span - .5)
    if not math.isfinite(offset):
        return "unknown"
    return "front" if offset < .18 else "three-quarter" if offset < .50 else "profile"


def view_scores(points):
    """Leave unobserved angles missing. A prompt asking for a profile may render a frontal face."""
    groups = {}
    for p in points:
        groups.setdefault(p["view"], []).append(p["face"])
    return {view: {"count": len(scores), "face": mean(scores)} for view, scores in groups.items()}


def tradeoff(history):
    """Three consecutive higher-likeness, lower-prompt checks. Never stop on this warning."""
    if len(history) < 4 or history[-1]["epoch"] < 6:
        return None
    signature = history[-1].get("signature")
    tail = history[-3:]

    def comparable(row):
        return row.get("signature") == signature and "balance" in row

    if not signature or not all(map(comparable, tail)):
        return None
    baseline = max(filter(comparable, history[:-3]), key=lambda r: r["clip"], default=None)
    if baseline and all(r["face"] >= baseline["face"] + .03 and
                        r["clip"] <= baseline["clip"] - .02 for r in tail):
        return {"baseline": baseline["epoch"], "current": tail[-1]["epoch"],
                "face_gain": tail[-1]["face"] - baseline["face"],
                "clip_drop": baseline["clip"] - tail[-1]["clip"]}


def preview_inputs(conds, prompts, seeds, pinned, original, original_prompts, original_seeds):
    """A live Samples edit replaces creative lines only. Reuse the original fixed encodings."""
    if not pinned:
        return conds, prompts, seeds
    from fizgig.families.sample_prompts import seed_at
    return (list(original[:pinned]) + list(conds), list(original_prompts[:pinned]) + list(prompts),
            [seed_at(original_seeds, i) for i in range(pinned)] +
            [seed_at(seeds, i) for i in range(len(prompts))])
