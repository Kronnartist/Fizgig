"""Read-only comparisons across one fixed preview recipe. Keep calibration and training independent."""
import re
from statistics import mean

from .intelligence import FACE_WINDOW, point, shortlist


def matched(rows, mode="turbo"):
    signature = rows[-1].get("signature") if rows else None
    if not signature:
        return []
    result = {}
    for r in rows:
        if r.get("signature") != signature or not isinstance(r.get("epoch"), int) or r["epoch"] < 1:
            continue
        scores = r.get("modes", {}).get(mode) or {}
        if point(r["epoch"], scores):
            result[r["epoch"]] = r
    if not result:
        return []
    count = len(list(result.values())[-1]["modes"][mode].get("per_prompt") or [None])
    return [r for r in result.values() if len(r["modes"][mode].get("per_prompt") or [None]) == count]


def candidates(rows, mode="turbo", primary=None):
    """Keep the incumbent, likeness and worst-view specialists plus one earlier diagnostic."""
    points = [point(r["epoch"], r["modes"][mode]) for r in matched(rows, mode)]
    if not points:
        return []
    picks = []
    def take(p, role):
        if p and all(p["epoch"] != other["epoch"] for other in picks) and len(picks) < 4:
            picks.append(dict(p, role=role))

    best = shortlist(points)
    take(next((p for p in points if p["epoch"] == primary), None), "Current pick")
    take(best[0], "Balanced")
    clean = [p for p in points if not p["repeated"]] or points
    high = max(clean, key=lambda p: (p["face"], p["floor"]))
    take(high, "Likeness")
    near = [p for p in clean if p["face"] >= high["face"] - FACE_WINDOW]
    strongest = max(near, key=lambda p: (p["floor"], p["clip"]))
    # Reserve a place for an earlier point with more prompt headroom. This does not grant export.
    earlier = [p for p in clean if p["epoch"] < best[0]["epoch"] and
               p["face"] >= high["face"] - 2 * FACE_WINDOW and p["clip"] > max(q["clip"] for q in near)]
    if earlier:
        take(max(earlier, key=lambda p: (p["clip"], p["face"])), "Flexibility test")
    take(strongest, "Weakest view")
    for p in best:
        take(p, p["role"])
    for p in sorted(near, key=lambda p: (p["clip"], p["floor"]), reverse=True):
        take(p, "Prompt fit")
    return picks


def diagnostics(rows, mode="turbo"):
    group = matched(rows, mode)
    if not group:
        return {}
    last = group[-1]
    prompts = last.get("scoring_text") or last.get("recipe", {}).get("prompts") or []
    stats, warnings = [], []
    per = [r["modes"][mode].get("per_prompt") or [] for r in group]
    for i, item in enumerate(per[-1]):
        text = prompts[i] if i < len(prompts) else ""
        views = [parts[i].get("view") for parts in per]
        target = next((t for t, pattern in (("three-quarter", r"\bthree[ -]quarters?\b|\b3/4\b"),
                                           ("profile", r"\b(side profile|profile view)\b"),
                                           ("front", r"\b(front[ -]facing|facing the camera)\b"))
                       if re.search(pattern, text, re.I)), None)
        known = [v for v in views if v in ("front", "three-quarter", "profile")]
        if target and len(known) >= 3 and target not in known:
            warnings.append(f"Prompt {i+1} requested {target}. The face detector found it in 0/{len(known)} "
                            "checks. Compare the base image and inspect the crop separately.")
        peak = max(range(len(per)), key=lambda j: per[j][i]["face"])
        stats.append(dict(index=i+1, prompt=text, view=item.get("view"), target=target,
                          face=item["face"], clip=item["clip"], peak=group[peak]["epoch"],
                          gap=item["face"] - per[peak][i]["face"]))
    if len(stats) > 1:
        worst = min(stats, key=lambda s: s["gap"])
        if worst["gap"] < -FACE_WINDOW:
            warnings.append(f"Review E{worst['peak']} for prompt {worst['index']}. "
                            f"Latest identity is {abs(worst['gap']):.3f} below its best.")
    return dict(epoch=last["epoch"], mode=mode, checks=len(group), prompts=stats, warnings=warnings,
                candidates=candidates(group, mode))


def performance(report):
    """Recent training time only. Preview, calibration and Studio work run separately."""
    recent = [r for r in report.get("profile", []) if r.get("seconds", 0) > 0][-5:]
    if not recent:
        return {}
    seconds = mean(r["seconds"] for r in recent)
    remaining = max(0, int(report.get("settings", {}).get("epochs") or 0) - recent[-1]["epoch"])
    return dict(seconds=round(seconds, 1), remaining=round(remaining * seconds) if remaining else None,
                peak=max(r.get("reserved") or 0 for r in recent))
