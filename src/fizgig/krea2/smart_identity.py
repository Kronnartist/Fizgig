"""Local photo and caption evidence for an optional, reviewable starting recipe."""
from collections import Counter
import math
import re
from statistics import median

from PIL import Image, ImageOps, ImageStat


TRAITS = re.compile(r"\b(?:blue|green|brown|hazel|grey|gray|almond[ -]shaped|wide[ -]set) eyes\b|"
                    r"\b(?:round|oval|heart[ -]shaped|square) face\b|\b(?:full|thin) lips\b|"
                    r"\b(?:high cheekbones|sharp jawline|button nose|freckles|dimples)\b", re.I)
PINS = """{trigger}, a close portrait of one person facing the camera, neutral expression, soft daylight --seed 1234
{trigger}, waist-up photo of one person, head turned 45 degrees left, both eyes visible, blue jacket, hands on hips, outside --seed 1235
{trigger}, close side profile of one person facing left, one visible eye, warm window light --seed 1236"""


def face_mask(path, size, box):
    """Heuristic for single-subject masks. Never edit an image or feed this score into identity."""
    if not path or not box:
        return ""
    try:
        with Image.open(path) as raw:
            mask = ImageOps.exif_transpose(raw)
            if mask.size != size:
                return "Mask size mismatch"
            mask = mask.convert("L")
            x, y, r, b = box
            dx, dy = (r-x)//5, (b-y)//5
            inner = mask.crop((x+dx, y+dy, r-dx, b-dy))
            if inner.width and inner.height and ImageStat.Stat(inner).mean[0] < 90:
                return "Mask weak over face"
    except (OSError, ValueError, Image.DecompressionBombError):
        return "Unreadable mask"
    return ""


def caption_hints(files, ext, trigger):
    """Count repeated structural descriptions. Return filenames, never full captions."""
    counts, examples = Counter(), []
    for p in files:
        side = p.with_suffix(ext)
        if side.is_symlink():
            continue
        try:
            text = side.read_text(encoding="utf-8-sig").casefold()
        except (OSError, UnicodeError):
            continue
        if trigger:
            text = re.sub(r"(?<!\w)" + re.escape(trigger.casefold()) + r"(?!\w)", " ", text)
        hits = set(TRAITS.findall(text))
        if hits:
            counts.update(hits)
            examples.append(p.name)
    return dict(examples=examples[:5], count=len(examples),
                frequent=[dict(trait=t, count=n) for t, n in counts.most_common(6)
                          if n >= max(3, len(files)*.35)])


def _dominant(rows, key):
    tags = [key(r) for r in rows]
    top = Counter(t for t in tags if t and t != "unknown").most_common(1)
    return top[0][1] if top else 0


def recommend(review, scan, captions, values, trigger):
    """Heuristics for one person. Never apply to an existing run, change paths or launch jobs."""
    rows = review["rows"]
    eligible = sorted((r for r in rows if r.get("rank")), key=lambda r: r["rank"])
    total, n = scan["total"], len(eligible)
    quality = Counter(flag for r in rows for flag in r["flags"] if not flag.startswith("Similar "))
    warnings = []
    def warn(text, examples=()):
        warnings.append(dict(text=text, examples=list(examples)[:5]))

    for issue in scan["issues"]:
        warn(f'{issue["count"]} · {issue["note"]}', issue["examples"])
    for flag, count in quality.most_common():
        warn(f"{count} · {flag}", [r["name"] for r in rows if flag in r["flags"]])
    if captions["frequent"]:
        warn("Repeated facial traits may compete with the trigger. Check " +
             ", ".join(f'{x["trait"]} ({x["count"]})' for x in captions["frequent"]), captions["examples"])
    if n < total:
        warn(f"{total-n} outside the suggested selection. Review before copying a balanced subset.",
             [r["name"] for r in rows if not r.get("rank")])
    missing = review["advice"]["missing"]
    if missing:
        warn("Missing head directions among eligible photos · " + ", ".join(missing))
    dominant = {k: _dominant(eligible, fn) for k, fn in (
        ("expression", lambda r: r["tags"][2]), ("pose", lambda r: r["tags"][3]),
        ("clothing", lambda r: r.get("clothes_group")), ("background", lambda r: r.get("background_group")))}
    repeated = [k for k, v in dominant.items() if n >= 5 and v >= n*.7]
    for key in repeated:
        warn(f"One {key} group covers {dominant[key]}/{n} eligible shots. Add varied examples or test variation.")
    native = median([r["mp"] for r in eligible]) if eligible else 0
    small = sum(r["tags"][0] == "distant" for r in eligible)
    mask_ready = (scan.get("masked") == total and not scan.get("mask_issues")
                  and not any("mask" in flag.lower() for flag in quality))
    summary = dict(total=total, eligible=n, native=round(native, 2), distant=small, mask_ready=mask_ready,
                   angles=review["advice"]["angles"], references=review["advice"]["suggested"],
                   warnings=warnings, dominant=dominant, changes=[], patch={}, reasons=[],
                   priority=[r["name"] for r in eligible[:5]])
    if n < 3:
        warn("At least three clear, distinct single-face photos are needed for this automatic recipe.")
        return summary
    if not trigger or trigger.lower() == "trigger_word":
        warn("Set the subject trigger on Start before applying a recipe.")
        return summary

    limited = n < 16 or n < total*.55 or len(missing) >= 2
    rank = 16 if limited else 32
    lr = "3e-5" if limited else "5e-5"
    # Count files the trainer will actually see. The eligibility list is advisory.
    budget = min(1920, max(240, n * (20 if limited else 30)))
    epochs = max(1, min(30, math.ceil(budget / total)))
    mp = "0.5" if native < .65 else "0.75" if native < .9 else "1.0"
    boost = small >= .45*n and float(mp) >= .75 and not values.get("MASKED_TRAINING")
    patch = dict(NETWORK_DIM=str(rank), NETWORK_ALPHA=str(rank), LEARNING_RATE=lr, ADAPTIVE_LR=False,
                 LR_SCHEDULER="constant", LR_WARMUP_STEPS="", MAX_TRAIN_EPOCHS=str(epochs),
                 DATASET_MEGAPIXELS=mp, BATCH_SIZE="1", GRADIENT_ACCUMULATION="1",
                 KREA2_PER_IMAGE_LR=False, FACE_BOOST=boost, KREA2_PROFILE=True, NATIVE_GQA=True,
                 KREA2_SMART=True, KREA2_SCORE=True, KREA2_CALIBRATE=True, KREA2_VALIDATION="Turbo only",
                 SAMPLE_ENABLED=True, SAMPLE_EVERY_N_EPOCHS="1", SAVE_EVERY_N_EPOCHS="1",
                 SAMPLE_LATER=False, SAVE_LATER=False, KREA2_ATTENTION_ONLY=False, TARGET_LAYERS="Full Model",
                 TRAINING_BLOCKS={}, KREA2_STOP=False, KREA2_OVERNIGHT=False)
    if boost:
        patch["FACE_BOOST_AREA"] = "Face only"
    if not str(values.get("KREA2_IDENTITY_PROMPTS") or "").strip():
        patch["KREA2_IDENTITY_PROMPTS"] = PINS
    if not str(values.get("SAMPLE_SEED") or "").strip().isdigit() or int(values.get("SAMPLE_SEED") or 0) <= 0:
        patch["SAMPLE_SEED"] = "1234"
    summary["reasons"] = [
        f"{n} usable of {total} · rank {rank}, alpha {rank}, constant {lr} for Muon. "
        + ("Reduced capacity for limited diversity." if limited else "Standard capacity for broader coverage."),
        f"{epochs} passes over all {total} files. Reanalyse after changing the folder or selection. "
        "Repeats and buckets affect actual steps.",
        f"Median eligible photo {native:.2f} MP · target {mp} MP. {small}/{n} distant faces. "
        + ("Use face-only boost." if boost else "Leave extra face weighting off."),
        "Start with full targets. " + ("Compare attention only on repeated scenes." if repeated
                                       else "Use the experiment planner to test narrower targets."),
        "Check no-trigger resemblance in Profiler before trying output preservation (DOP).",
        "Preview and save every epoch. Score fixed views, then calibrate three Turbo checkpoints. "
        "Scoring may download models on first use. Stopping and overnight profiling stay off.",
    ]
    for key, value in patch.items():
        if str(values.get(key)) != str(value):
            summary["changes"].append(dict(key=key, before=values.get(key), after=value))
            summary["patch"][key] = value
    return summary


def analyze(folder, values, trigger):
    from fizgig.web.krea2_lab import inspect_dataset
    from fizgig.krea2.lab import pictures
    from fizgig.krea2.curation import review
    from fizgig.families import form
    from fizgig.families.registry import get
    if (form._kind(get("krea2"), values) != "standard" or values.get("RESUME_TRAINING")
            or values.get("__continue") or values.get("FAMILY_FT_CONTINUE") or values.get("FAMILY_MULTICONCEPT")
            or values.get("FAMILY_MULTI_PERSON") or str(values.get("NETWORK_TYPE", "")).lower().startswith("lokr")
            or str(values.get("OPTIMIZER_TYPE", "")).lower() != "muon"):
        raise ValueError("Use Smart Identity 5090 on a fresh, single-subject Muon LoRA.")
    trigger = (trigger or values.get("CAPTION_TRIGGER_WORD") or "").strip(" ,")
    scan = inspect_dataset(folder, values, trigger)
    ext = str(values.get("DATASET_CAPTION_EXT") or ".txt").strip()
    hints = caption_hints(pictures(folder), ext, trigger)
    return recommend(review(folder), scan, hints, values, trigger)
