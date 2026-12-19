"""Krea 2 selection and trend analysis. All inputs come from matched, saved preview checks."""
import math
import re
from statistics import mean

# Practical cosine tolerances, not calibrated probabilities.
FACE_WINDOW = .030
PROMPT_WINDOW = .012


def scoring_text(text, trigger):
    """Avoid rewarding a model for matching just the token used to activate the LoRA."""
    if not trigger:
        return text
    return re.sub(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", " ", text, flags=re.I).strip(" ,.")


def _valid(row):
    return all(isinstance(row.get(k), (int, float)) and math.isfinite(row[k]) for k in ("face", "clip"))


def point(epoch, scores):
    """Worst prompt and face contribute independently. A missing sample invalidates a whole check."""
    if not _valid(scores):
        return None
    parts = scores.get("per_prompt") or [scores]
    if not all(_valid(s) for s in parts):
        return None
    result = dict(epoch=epoch, face=scores["face"], clip=scores["clip"],
                  floor=min(s["face"] for s in parts), detail=min(s["clip"] for s in parts),
                  count=len(parts), views=len(scores.get("views", {})),
                  repeated=bool(scores.get("repeat_warning")))
    if "strength" in scores:
        result["strength"] = scores["strength"]
    return result


def joint(epoch, modes):
    items = [point(epoch, s) for s in modes]
    if not items or not all(items) or len({p["count"] for p in items}) != 1:
        return None
    return dict(epoch=epoch, face=mean(p["face"] for p in items), clip=mean(p["clip"] for p in items),
                floor=min(p["floor"] for p in items), detail=min(p["detail"] for p in items),
                views=min(p["views"] for p in items), count=items[0]["count"],
                repeated=any(p["repeated"] for p in items))


def shortlist(points):
    """Select a balanced knee, a likeness specialist and a flexible alternative without duplicates."""
    valid = [p for p in points if p]
    if not valid:
        return []
    highest = max(p["face"] for p in valid)
    eligible = [p for p in valid if p["face"] >= highest - FACE_WINDOW]
    clean = [p for p in eligible if not p["repeated"]]
    eligible = clean or eligible
    best_prompt = max(p["clip"] for p in eligible)
    best_floor = max(p["floor"] for p in eligible)
    best_detail = max(p["detail"] for p in eligible)

    def cost(p):
        face = (highest - p["face"]) / FACE_WINDOW
        prompt = (best_prompt - p["clip"]) / PROMPT_WINDOW
        worst = (best_floor - p["floor"]) / (.04) + (best_detail - p["detail"]) / (.02)
        return max(face, prompt) + .20 * (face + prompt) + .12 * worst

    def order(p):
        return (cost(p), -p["floor"], -p["clip"], p["epoch"], abs(p.get("strength", 1.) - 1.))

    picks = []
    def take(pool, role, key):
        unseen = [p for p in pool if p["epoch"] not in {q["epoch"] for q in picks}]
        if unseen:
            picks.append(dict(min(unseen, key=key), role=role))

    take(eligible, "Balanced", order)
    # Keep the extremes when distinct. A winner may already represent one extreme.
    for role, key in (("Identity", lambda p: (-p["face"], -p["floor"], order(p))),
                      ("Creative", lambda p: (-p["clip"], -p["detail"], order(p)))):
        take([min(eligible, key=key)], role, key)
    # Still calibrate up to three available checkpoints, even early in training.
    for pool in (eligible, valid):
        while len(picks) < min(3, len({p["epoch"] for p in pool})):
            take(pool, "Alternative", order)
    return picks


def strength_check(base, candidate):
    """A larger scale cannot buy likeness by sacrificing average prompt fit (or the reverse)."""
    if not base or not _valid(base) or not _valid(candidate):
        return "Missing baseline"
    if candidate["strength"] == 1.:
        return ""
    if candidate["face"] < base["face"]:
        return "Mean identity fell"
    if candidate["clip"] < base["clip"]:
        return "Mean prompt fit fell"
    a, b = base.get("per_prompt") or [], candidate.get("per_prompt") or []
    if len(a) != len(b) or not all(_valid(x) for x in a + b):
        return "Incomplete matched prompts"
    if any(y["face"] < x["face"] - .02 or y["clip"] < x["clip"] - .01 for x, y in zip(a, b)):
        return "Individual prompt or identity fell"
    if candidate.get("repeat_warning") and not base.get("repeat_warning"):
        return "Possible repeated image"
    if candidate["face"] - base["face"] < .003 and candidate["clip"] - base["clip"] < .001:
        return "Change too small"
    return ""


def calibrated(points):
    """Return the actual measured row, including paths and any individual scores."""
    base = {p["epoch"]: p for p in points if p["strength"] == 1.}
    pairs = [(p, point(p["epoch"], p)) for p in points if not strength_check(base.get(p["epoch"]), p)]
    picks = shortlist([q for _, q in pairs])
    if picks:
        first = picks[0]
        return next(p for p, q in pairs if q and q["epoch"] == first["epoch"] and
                    q["strength"] == first["strength"])


def health(rows, mode="turbo"):
    """Use only one prompt, seed, reference and scoring recipe. Gaps break every stop streak."""
    sig = rows[-1].get("signature") if rows else None
    if not sig:
        return {}
    series = [point(r["epoch"], r.get("modes", {}).get(mode, {})) if r.get("signature") == sig else None
              for r in rows]
    complete = [p for p in series if p]
    if not complete:
        return {}
    picks = shortlist(complete)
    best = picks[0]
    tail = series[-4:]
    reliable = len(tail) == 4 and all(tail) and len({p["count"] for p in tail}) == 1
    latest = complete[-1]
    plateau = prompt_loss = decline = False
    if reliable:
        plateau = (max(p["face"] for p in tail) - min(p["face"] for p in tail) <= .008 and
                   max(p["clip"] for p in tail) - min(p["clip"] for p in tail) <= .005)
        prior = shortlist([p for p in series[:-3] if p])
        if prior and prior[0]["epoch"] < tail[1]["epoch"] and prior[0]["count"] == latest["count"]:
            anchor = prior[0]
            prompt_loss = all(p["clip"] <= anchor["clip"] - PROMPT_WINDOW for p in tail[1:])
            decline = latest["epoch"] >= 6 and all(
                (p["face"] <= anchor["face"] - .04 and p["clip"] <= anchor["clip"] + .002) or
                (p["clip"] <= anchor["clip"] - PROMPT_WINDOW and p["face"] <= anchor["face"] + .005)
                for p in tail[1:])
    status = ("Missed check" if not series[-1] else "Review earlier checkpoint" if decline else
              "Prompt fit falling" if prompt_loss else "Review repeated images" if latest["repeated"] else
              "Plateau" if plateau else "Tracking" if reliable else "Gathering evidence")
    return dict(status=status, latest=latest, recommended=best["epoch"], shortlist=picks,
                history=series, plateau=plateau, prompt_loss=prompt_loss, declining=decline,
                identity_gap=latest["face"] - latest["floor"], mode=mode,
                face_change=latest["face"] - best["face"], prompt_change=latest["clip"] - best["clip"])


def repeated(samples, references):
    """Detect near pixel copies only. A signal for review, never proof of memorization."""
    import numpy as np
    def distance(a, b):
        return float(np.abs(a - b).mean())
    for i, photo in enumerate(samples):
        if any(distance(photo, other) < .018 for other in references):
            return "Near copy of a reference"
        if any(distance(photo, other) < .012 for other in samples[:i]):
            return "Nearly identical previews"
    return ""


def clip_sections(text, tokenizer):
    """Fit complete clauses in CLIP's context. Preserve late details on long training previews."""
    def count(s):
        return len(tokenizer.encode(s))

    if count(text) <= 75:
        return [text]
    parts, current = [], ""
    for phrase in re.split(r"(?<=[,.!?])\s+", text.strip()):
        units = [phrase] if count(phrase) <= 75 else phrase.split()
        for unit in units:
            if count(unit) > 75:
                raise ValueError("A single word is too long for the prompt scorer. Shorten it in Samples.")
            expanded = (current + " " + unit).strip()
            if count(expanded) <= 75:
                current = expanded
            else:
                parts.append(current)
                current = unit
    if current:
        parts.append(current)
    # A very short tail can otherwise dominate the average. Rebalance at a word boundary.
    if len(parts) > 1 and count(parts[-1]) < 20:
        words = (parts[-2] + " " + parts[-1]).split()
        # Prefer the midpoint between clauses. A single long clause can be split at a word boundary.
        choices = []
        for i in range(1, len(words)):
            a, b = " ".join(words[:i]), " ".join(words[i:])
            left, right = count(a), count(b)
            if max(left, right) <= 75:
                penalty = 0 if a[-1] in ",.!?" else 14
                choices.append((abs(left - right) + penalty, a, b))
        if choices:
            _, parts[-2], parts[-1] = min(choices)
    return parts
