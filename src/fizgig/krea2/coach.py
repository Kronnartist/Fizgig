"""Read-only guidance from matched preview histories and saved preview files."""
import re
from pathlib import Path

from .intelligence import health


def advice(h):
    tail = h["history"][-4:]
    if not tail[-1]:
        return "Wait", "Latest check missing. Verify the preview and face detection."
    if tail[-1]["repeated"]:
        return "Inspect", "Compare with references before extending training. Possible repetition."
    if (len(tail) < 4 or not all(tail) or len({p["count"] for p in tail}) != 1
            or any(a["epoch"] >= b["epoch"] for a, b in zip(tail, tail[1:]))):
        return "Wait", "Need four consecutive comparable preview checks."
    if tail[-1]["count"] < 2:
        return "Inspect", "Only one view. Check a changed outfit and a second angle before deciding."
    if h["declining"]:
        return "Review stop", "Three weaker checks. Compare the saved pick before spending more steps."
    if h["prompt_loss"]:
        return "Review LR", "Likeness may be trading off against edits. Test a lower learning rate in a separate run."
    if h["plateau"]:
        return "Compare", "Small changes across four checks. Test a new scene before extending."
    return "Continue", "No persistent decline across the last four checks. Keep monitoring the weakest view."


def timeline(rows, mode):
    """Reconstruct historical advice without looking ahead, bounded for long runs."""
    events = []
    for end in range(max(1, len(rows)-11), len(rows)+1):
        h = health(rows[:end], mode)
        if not h:
            continue
        action, why = advice(h)
        if not events or (action, why) != (events[-1]["action"], events[-1]["why"]):
            events.append(dict(epoch=rows[end-1]["epoch"], action=action, why=why))
    return events


def matched(folder, name, rows, h):
    """Never pair different modes, recipes, seeds or ambiguous older rerenders."""
    if not rows or not h.get("history") or not h["history"][-1]:
        return []
    last = rows[-1]
    pick = h["recommended"]
    if pick == last["epoch"] or not last.get("signature"):
        return []
    candidates = [r for r in rows if r.get("epoch") == pick and r.get("signature") == last["signature"]]
    if len(candidates) != 1:
        return []
    recipe = last.get("recipe") or {}
    seeds = recipe.get("seeds")
    if (not isinstance(seeds, list) or recipe != candidates[0].get("recipe") or
            ("turbo" if recipe.get("turbo") else "raw") != h["mode"]):
        return []
    folder = Path(folder) / "sample"
    pattern = re.compile(re.escape(name) + r"_e(\d{6})_(\d{2})_\d{14}_(\d+)\.png")
    matches = {}
    try:
        if folder.is_symlink() or getattr(folder, "is_junction", lambda: False)():
            return []
        for p in folder.iterdir():
            m = pattern.fullmatch(p.name)
            if not m:
                continue
            epoch, idx, seed = map(int, m.groups())
            if epoch not in (pick, last["epoch"]) or idx >= min(len(seeds), h["latest"]["count"], 6):
                continue
            row = last if epoch == last["epoch"] else candidates[0]
            saved = row.get("preview_files")
            if saved is not None and (idx >= len(saved) or saved[idx] != p.name):
                continue
            if seeds[idx] == seed and not p.is_symlink() and p.is_file():
                matches.setdefault((epoch, idx), []).append(str(p))
    except OSError:
        return []
    result = []
    for i, seed in enumerate(seeds[:6]):
        a, b = matches.get((pick, i), []), matches.get((last["epoch"], i), [])
        if len(a) == len(b) == 1:
            result.append(dict(index=i+1, seed=seed, best=a[0], latest=b[0]))
    return result
