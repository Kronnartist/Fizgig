"""Read-only Krea 2 Lab selection for the Profiler. No model or torch imports in the server."""
import json
import math
from pathlib import Path
import re


def _paths(record):
    name = record.get("lora") or ""
    if (record.get("family") != "krea2" or not record.get("output_dir") or not name
            or Path(name).name != name or name in (".", "..") or "/" in name or "\\" in name):
        raise ValueError("Choose a Krea 2 Lab run.")
    root = Path(record["output_dir"])
    return root, name, root / "krea2_lab" / name / "report.json"


def _selection(data, root, name):
    """Prefer a measured Turbo strength. Otherwise rank saved 1.00 checks on the last recipe."""
    rows = data.get("checks") or []
    signature = rows[-1].get("signature") if rows else None
    available = {}
    for row in rows:
        if not signature or row.get("signature") != signature:
            continue
        scores = row.get("modes", {}).get("turbo", {})
        if not all(math.isfinite(float(scores.get(k, "nan"))) for k in ("face", "clip")):
            continue
        epoch = int(row["epoch"])
        path = root / f"{name}-{epoch:06d}.safetensors"
        if epoch > 0 and path.is_file():
            available[epoch] = (row, path, scores)
    if not available:
        raise ValueError("No saved Turbo checkpoint with a valid identity score for the latest recipe.")
    calibration = data.get("calibration") or {}
    winner = (data.get("calibrated") or {}).get("turbo") or {}
    epoch, scale = winner.get("epoch"), float(winner.get("strength", 0))
    if (calibration.get("status") in ("complete", "partial") and epoch in available
            and epoch in calibration.get("completed", []) and 0 < scale <= 2):
        row, path, _ = available[epoch]
        return row, path, scale, "Calibrated Turbo"
    row, path, _ = max(available.values(), key=lambda p: (p[2]["face"], p[2]["clip"]))
    return row, path, 1., "Best Turbo likeness at 1.00"


def prepare(record, size=768):
    """Re-read the finished report at dispatch. Never accept output paths from the browser."""
    from fizgig.utils.st_meta import read_metadata

    root, name, report = _paths(record)
    if size not in (768, 1024):
        raise ValueError("Choose 768 or 1024 pixels.")
    data = json.loads(report.read_text(encoding="utf8"))
    if data.get("name") != name:
        raise ValueError("The Lab report belongs to a different run.")
    row, path, scale, source = _selection(data, root, name)
    refs = data.get("references") or []
    if not record.get("image_folder") or len(refs) != 3:
        raise ValueError("Auto needs three saved Lab reference photos from one person.")
    folder = Path(record["image_folder"]).resolve()
    photos = [(folder / n).resolve() for n in refs]
    if len(set(photos)) != 3 or any(p.parent != folder or not p.is_file() for p in photos):
        raise ValueError("Check the three original Lab reference photos. Some are missing or duplicated.")
    values = record.get("values") or {}
    if values.get("FAMILY_MULTI_PERSON"):
        raise ValueError("Auto is for a single subject.")
    md = read_metadata(str(path)) or {}
    trigger = str(md.get("modelspec.trigger_phrase") or md.get("ss_trigger_word")
                  or values.get("CAPTION_TRIGGER_WORD") or "").strip(" ,")
    if not trigger or trigger.lower() == "trigger_word" or "\n" in trigger:
        raise ValueError("A single identity trigger is required.")
    # Follow the class named in the training previews. Never infer it from the photos.
    text = " ".join(row.get("recipe", {}).get("prompts") or [])
    match = re.search(r"\b(?:woman|man|person)\b", text, re.I)
    subject = match.group().lower() if match else "person"
    controls = [f"a portrait photograph of a {subject}, facing the camera, neutral expression, soft daylight",
                f"a waist-up photograph of a {subject}, three-quarter view, dark coat, outdoors, smiling",
                f"a candid photograph of a {subject} sitting in a cafe, looking to the side, warm window light"]
    if any(re.search(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", p, re.I) for p in controls):
        raise ValueError("The trigger also occurs in a control prompt. Choose a distinct trigger.")
    return dict(family="krea2", mode="auto", lora=str(path), baselines=list(map(str, photos)),
                prompt=f"{trigger}, {controls[0]}", class_prompt=controls[0], size=size,
                auto=dict(source=source, epoch=row["epoch"], strength=scale, trigger=trigger, controls=controls))


def sources(records):
    """Only the newest record for each output can own its current set of checkpoints."""
    seen, items = set(), []
    for rec in records:
        if rec.get("family") != "krea2":
            continue
        try:
            _, name, report = _paths(rec)
        except ValueError:
            continue
        if report in seen:
            continue
        seen.add(report)
        values = rec.get("values") or {}
        upcoming = rec.get("result") == "running" and (values.get("KREA2_SCORE") or values.get("KREA2_CALIBRATE"))
        if not upcoming and not report.is_file():
            continue
        item = dict(id=rec["id"], name=name, state=rec.get("result"))
        if item["state"] == "running":
            item["note"] = "Waiting for training and any strength calibration to finish."
        else:
            try:
                job = prepare(rec)
                a = job["auto"]
                item.update(epoch=a["epoch"], strength=a["strength"], source=a["source"],
                            file=Path(job["lora"]).name, trigger=a["trigger"], photos=job["baselines"])
            except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
                item["error"] = str(exc)[:220]
        items.append(item)
        if len(items) >= 24:
            break
    return items
