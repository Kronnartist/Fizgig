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
                auto=dict(source=source, epoch=row["epoch"], strength=scale, trigger=trigger,
                          subject=subject, controls=controls))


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
                            file=Path(job["lora"]).name, trigger=a["trigger"], subject=a["subject"], photos=job["baselines"])
            except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
                item["error"] = str(exc)[:220]
        items.append(item)
        if len(items) >= 24:
            break
    return items



# First two scenes guide the search. The rest stay unseen until the final comparison.
# A second description tests the requested attribute against a plausible alternative.
SUITES = {
    "person": [
        "a photo of a {subject} holding a red umbrella in the rain | a photo of a {subject} holding a blue umbrella in the rain",
        "a {subject} in a white shirt reading a book in a library | a {subject} in a white shirt using a laptop in a library",
        "a smiling {subject} wearing a yellow coat in a snowy forest | a smiling {subject} wearing a black coat in a snowy forest",
        "a three-quarter portrait of a {subject} on a beach at sunset | a three-quarter portrait of a {subject} on a beach at noon",
        "a {subject} in a green jacket playing an acoustic guitar | a {subject} in a green jacket playing a violin",
        "a side profile photograph of a {subject} in a quiet cafe | a front-facing photograph of a {subject} in a quiet cafe",
    ],
    "object": [
        "a {subject} on a red background | a {subject} on a blue background",
        "a {subject} on a wooden table next to a book | a {subject} on a wooden table next to a lamp",
        "a {subject} on sand by the ocean | a {subject} on snow in the mountains",
        "a close-up of a {subject} surrounded by pink roses | a close-up of a {subject} surrounded by sunflowers",
        "a {subject} in a modern kitchen at night | a {subject} in a modern kitchen in daylight",
        "an overhead view of a {subject} on a striped blanket | an overhead view of a {subject} on a checkered blanket",
    ],
    "style": [
        "a red sailboat at sea under a cloudy sky | a yellow sailboat at sea under a cloudy sky",
        "a black cat on a windowsill | a black dog on a windowsill",
        "a city street at night in the rain | a sunny city street at noon",
        "a bowl of lemons on a blue table | a bowl of apples on a blue table",
        "a snowy mountain cabin among pine trees | a wooden cabin on a tropical beach",
        "a dancing figure in a green dress | a dancing figure in a red dress",
    ],
}


def configure(job, options):
    """V2 takes local test descriptions. A blank line never counts as a test."""
    if not isinstance(options, dict):
        raise ValueError("Invalid prompt test settings.")
    kind, depth = options.get("kind", "person"), options.get("depth", "quick")
    if kind not in SUITES or depth not in ("quick", "deep", "ultimate"):
        raise ValueError("Choose a supported subject and search depth.")
    spec = job["auto"]
    trigger = spec["trigger"]
    if not trigger or len(trigger) > 120 or any(ch in trigger for ch in "\r\n|"):
        raise ValueError("Enter a single trigger for the LoRA.")
    subject = str(options.get("subject") or "").strip() or spec.get("subject", "person")
    if not subject or len(subject) > 80 or any(ch in subject for ch in "\r\n|{}"):
        raise ValueError("Enter a short, plain subject description.")
    text = options.get("prompts") or "\n".join(SUITES[kind])
    if not isinstance(text, str) or len(text) > 8000:
        raise ValueError("Enter up to 8,000 characters of test prompts.")
    if kind == "object" and "{subject}" in text and not str(options.get("subject") or "").strip():
        raise ValueError("Name the object or character to use for {subject}.")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not 4 <= len(lines) <= 10:
        raise ValueError("Use 4 to 10 scenes. The first two guide the search and the rest check the finalists.")
    scenes, seen = [], set()
    for i, line in enumerate(lines, 1):
        fields = [p.replace("{subject}", subject).strip() for p in line.split("|")]
        if len(fields) > 2 or not all(fields) or any(len(p) > 450 for p in fields):
            raise ValueError(f"Scene {i} needs a short prompt and at most one alternative separated by |.")
        if any(re.search(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", p, re.I) for p in fields):
            raise ValueError(f"Remove the trigger from scene {i}. It is added automatically.")
        keys = {" ".join(p.casefold().split()) for p in fields}
        if len(keys) != len(fields) or seen.intersection(keys):
            raise ValueError(f"Use distinct prompts and alternatives. Check scene {i}.")
        seen.update(keys)
        scenes.append(dict(prompt=fields[0], contrast=fields[1] if len(fields) == 2 else ""))
    job.update(prompt=f"{trigger}, {scenes[0]['prompt']}", class_prompt=scenes[0]["prompt"])
    two_way = options.get("two_way", False) is True
    if two_way:
        reverse = [dict(prompt=s["contrast"], contrast=s["prompt"], reverse_of=i)
                   for i, s in enumerate(scenes) if i >= 2 and s["contrast"]]
        if not reverse:
            raise ValueError("Add an alternative after | on a validation line (3 or later), or turn off two-way tests.")
        scenes.extend(reverse)
    spec.update(version=2, kind=kind, depth=depth, scenes=scenes, two_way=two_way, subject=subject)
    return job


def standalone(options, size):
    """Use any local Krea 2 adapter, including files without Lab history. No client output paths."""
    from fizgig.families.registry import family_of_lora
    from fizgig.utils.st_meta import read_metadata

    path = Path(str(options.get("lora", ""))).resolve()
    if size not in (768, 1024) or path.suffix.lower() != ".safetensors" or not path.is_file():
        raise ValueError("Choose an existing Krea 2 .safetensors file and a supported size.")
    if getattr(family_of_lora(str(path)), "key", "") != "krea2":
        raise ValueError("This file was not recognized as a Krea 2 LoRA.")
    md = read_metadata(str(path)) or {}
    trigger = str(options.get("trigger") or md.get("modelspec.trigger_phrase")
                  or md.get("ss_trigger_word") or "").strip(" ,")
    scale = float(options.get("strength", 1.))
    if not .1 <= scale <= 2:
        raise ValueError("Starting strength must be between 0.10 and 2.00.")
    refs = options.get("photos")
    if not isinstance(refs, list) or not 1 <= len(refs) <= 12:
        raise ValueError("Choose 1 to 12 reference images.")
    paths = [Path(str(photo)).resolve() for photo in refs]
    if len(set(paths)) != len(paths) or any(not p.is_file() or p.suffix.lower() not in
                                           {".jpg", ".jpeg", ".png", ".webp", ".bmp"} for p in paths):
        raise ValueError("Select distinct, readable reference images.")
    spec = dict(source=path.name, epoch=None, trigger=trigger, strength=scale)
    return configure(dict(family="krea2", mode="auto", size=size, lora=str(path),
                          baselines=list(map(str, paths)), auto=spec), options)
