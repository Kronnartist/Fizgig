"""Read-only Krea 2 Lab selection for the Profiler. No model or torch imports in the server."""
import json
import math
from pathlib import Path
import re


def memory_wait(plan, stats):
    """Use Fizgig's existing device monitor. No CUDA context in the web server."""
    if (plan.get("device") != "cuda" or "5090" not in str(stats.get("device_name", ""))
            or plan.get("lowmem") or plan.get("blocks_to_swap") not in ("auto", 0)):
        return ""
    used, total = stats.get("vram") or [0, 0]
    if total < 30 * 2**30:
        return ""
    free = max(0., (total - used) / 2**30)
    if free < 20:
        return (f"Waiting for 20 GiB free on the 5090 ({free:.1f} GiB free). "
                "Close other GPU workloads when ready, or cancel this profile.")
    return ""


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
    if data.get("objective") == "protected":
        from fizgig.krea2.intelligence import point, shortlist
        picks = shortlist([point(e, scores) for e, (_, _, scores) in available.items()])
        if picks:
            row, path, _ = available[picks[0]["epoch"]]
            return row, path, 1., "Protected Turbo at 1.00"
    row, path, _ = max(available.values(), key=lambda p: (p[2]["face"], p[2]["clip"]))
    return row, path, 1., "Best Turbo likeness at 1.00"


def prepare(record, size=768, *, compare=False):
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
    extra = {}
    if compare:
        from fizgig.krea2.checkpoints import candidates
        latest = data["checks"][-1].get("signature")
        available = []
        for item in data["checks"]:
            e = item.get("epoch")
            if item.get("signature") == latest and isinstance(e, int) and e > 0:
                file = root / f"{name}-{e:06d}.safetensors"
                if file.is_file() and not file.is_symlink() and file.resolve().parent == root.resolve():
                    available.append(item)
        picks = candidates(available, primary=row["epoch"])
        if len(picks) < 2 or picks[0]["epoch"] != row["epoch"]:
            raise ValueError("V4 needs two or more matching saved Turbo epochs including the current pick.")
        extra["checkpoints"] = [dict(epoch=p["epoch"], role=p["role"],
                                     strength=scale if p["epoch"] == row["epoch"] else 1.,
                                     path=str(root / f"{name}-{p['epoch']:06d}.safetensors")) for p in picks]
        extra["training_folder"] = str(folder)
    return dict(family="krea2", mode="auto", lora=str(path), baselines=list(map(str, photos)), **extra,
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
        upcoming = rec.get("result") == "running" and any(values.get("KREA2_" + key) for key in
                                                          ("SCORE", "CALIBRATE", "SMART", "OVERNIGHT"))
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
# Six paired portrait prompts. Explicit clothing and camera framing help keep faces visible.
PORTRAITS = [
    "headshot of one {subject} in a red sweater by a brick wall | headshot of one {subject} in a gray sweater by a brick wall",
    "portrait of one {subject} wearing a blue coat indoors | portrait of one {subject} wearing a red coat indoors",
    "a smiling {subject} wearing a yellow coat in a snowy forest | a smiling {subject} wearing a black coat in a snowy forest",
    "a three-quarter portrait of one {subject} in a cotton shirt on a beach at sunset | a three-quarter portrait of one {subject} in a cotton shirt on a beach at noon",
    "a portrait of one {subject} in a green jacket playing an acoustic guitar | a portrait of one {subject} in a green jacket playing a violin",
    "a side profile headshot of one {subject} wearing a brown shirt in an empty cafe | a front-facing headshot of one {subject} wearing a brown shirt in an empty cafe",
]

SUITES = {
    "person": [
        "a photo of a {subject} holding a red umbrella in the rain | a photo of a {subject} holding a blue umbrella in the rain",
        "a {subject} in a white shirt reading a book in a library | a {subject} in a white shirt using a laptop in a library",
        "a smiling {subject} wearing a yellow coat in a snowy forest | a smiling {subject} wearing a black coat in a snowy forest",
        "a three-quarter portrait of a {subject} on a beach at sunset | a three-quarter portrait of a {subject} on a beach at noon",
        "a {subject} in a green jacket playing an acoustic guitar | a {subject} in a green jacket playing a violin",
        "a close-up side profile photograph of a {subject} alone in an empty cafe | "
        "a close-up front-facing photograph of a {subject} alone in an empty cafe",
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


# Full prompts keep the two search tasks separate from the eight remaining dimensions.
CHALLENGES = {
    "person": [
        "a photo of a {subject} in a denim jacket | a photo of a {subject} in a silk blouse",
        "a {subject} holding a red book | a {subject} holding a blue book",
        "a laughing {subject} in a cafe | a frowning {subject} in a cafe",
        "a side profile photo of a {subject} outdoors | a front-facing photo of a {subject} outdoors",
        "a close-up photo of a {subject} at a pier | a waist-up photo of a {subject} at a pier",
        "a portrait of a {subject} in a snowy park | a portrait of a {subject} at a sunny beach",
        "a photo of a {subject} lit by candles | a photo of a {subject} lit by bright daylight",
        "a {subject} painting a canvas | a {subject} playing a violin",
        "a {subject} wearing a straw hat | a {subject} wearing a knitted wool cap",
        "an oil painting of a {subject} | a studio photograph of a {subject}",
    ],
    "object": SUITES["object"] + [
        "a {subject} in a white room | a {subject} in a purple room",
        "a {subject} in a pencil drawing | a {subject} in a photograph",
        "a {subject} under a spotlight | a {subject} in diffuse daylight",
        "a close view of a {subject} on grass | a wide view of a {subject} on grass",
    ],
    "style": SUITES["style"] + [
        "a tiny orange robot | a giant orange robot",
        "a man holding a map | a man holding a camera",
        "a close-up view of a flower | a wide field of flowers",
        "a village street in heavy rain | a village street in bright sunlight",
    ],
}


# Supplemental scenes stay outside adaptive search and finalist selection.
AUDIT = {
    "person": [
        ("Accessories", "a portrait of a {subject} wearing a red scarf", "a portrait of a {subject} wearing a blue scarf"),
        ("Expression", "a close-up of a smiling {subject}", "a close-up of a serious {subject}"),
        ("Lighting", "a photo of a {subject} in soft morning sun", "a photo of a {subject} in neon light at night"),
        ("Style", "a watercolor portrait of a {subject}", "a realistic photograph of a {subject}"),
        ("Framing", "a close-up of a {subject} outdoors", "a waist-up photo of a {subject} outdoors"),
        ("Setting", "a {subject} in a music studio", "a {subject} in a greenhouse"),
    ],
    "object": [
        ("Setting", "a {subject} in a garden", "a {subject} in a kitchen"),
        ("Lighting", "a {subject} in warm orange light", "a {subject} in cool blue light"),
        ("Material", "a {subject} on a glass shelf", "a {subject} on a brick shelf"),
        ("Style", "a sketch of a {subject}", "a studio photo of a {subject}"),
        ("Framing", "a {subject} in the distance", "a close-up of a {subject}"),
        ("View", "a {subject} seen from above", "a {subject} seen from the side"),
    ],
    "style": [
        ("Color", "a violet bicycle", "a green bicycle"),
        ("Weather", "a lighthouse during a storm", "a lighthouse in calm sunshine"),
        ("Content", "a child-sized toy train on a table", "a toy airplane on a table"),
        ("Lighting", "a street market in moonlight", "a street market in daylight"),
        ("Action", "a horse jumping over a fence", "a horse grazing beside a fence"),
        ("Setting", "a car on a coastal highway", "a car on a desert highway"),
    ],
}


def add_audit(spec, seen):
    """Use fresh non-overlapping test descriptions for the locked selection."""
    start = spec["audit_start"] = len(spec["scenes"])
    needed = {"quick": 2, "deep": 3, "ultimate": 4}[spec["depth"]]
    for category, a, b in AUDIT[spec["kind"]]:
        first, second = (t.replace("{subject}", spec["subject"]) for t in (a, b))
        if any(" ".join(t.casefold().split()) in seen or
               re.search(r"(?<!\w)" + re.escape(spec["trigger"]) + r"(?!\w)", t, re.I) for t in (first, second)):
            continue
        index = len(spec["scenes"])
        spec["scenes"].extend([dict(prompt=first, contrast=second, category=category),
                               dict(prompt=second, contrast=first, reverse_of=index, category=category)])
        if len(spec["scenes"]) - start == 2 * needed:
            return
    raise ValueError("Too many prompts overlap the independent tests. Change a few descriptions.")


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
    if options.get("benchmark") is True:
        from fizgig.krea2.benchmark import configure as setup_benchmark
        return setup_benchmark(job, options, subject)
    text = options.get("prompts") or "\n".join(SUITES[kind])
    if not isinstance(text, str) or len(text) > 8000:
        raise ValueError("Enter up to 8,000 characters of test prompts.")
    if (kind == "object" and ("{subject}" in text or options.get("version") == 3)
            and not str(options.get("subject") or "").strip()):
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
    if options.get("version") == 4:
        from fizgig.krea2.studio_check import setup
        if kind != "person" or not job.get("checkpoints"):
            raise ValueError("V4 requires a single-person Krea 2 Lab run with multiple saved epochs.")
        spec.update(version=4, resume=options.get("resume", True) is True, vision=options.get("vision", True) is True)
        if options.get("enhanced") is True:
            spec.update(enhanced=True, vision=True)
        setup(spec)
    elif options.get("version") == 3:
        spec.update(version=3, resume=options.get("resume", True) is True, vision=options.get("vision", True) is True)
        add_audit(spec, seen)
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


def recent(folder):
    """Read a bounded list of completed local sidecars, including profile collections one level down."""
    benchmarks = {}
    root = Path(folder).resolve()
    result = []
    try:
        paths = sorted((*root.glob("*_auto_*.json"), *root.glob("*/*_auto_*.json")),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return result
    for path in paths[:24]:
        try:
            page = path.with_suffix(".html")
            if (not page.is_file() or not page.resolve().is_relative_to(root) or
                    not path.resolve().is_relative_to(root) or path.stat().st_size > 8_000_000):
                continue
            data = json.loads(path.read_text(encoding="utf8"))
            auto = data["auto_profile"]
            if data["architecture"] != "krea2" or data["html_report"] != page.name:
                continue
            result.append(dict(path=str(page), name=data["lora_name"], created=data["created"],
                               version=auto.get("version", 1), renders=auto["renders"],
                               changed=bool(auto["exports"]), use_at=auto.get("use_at", auto["strength"])))
            if auto.get("benchmark") and auto.get("overall"):
                from fizgig.krea2.benchmark import comparison
                group = auto["cohort"]
                if isinstance(group, str) and isinstance(auto["overall"], dict):
                    result[-1].update(benchmark=True, overall=auto["overall"], cohort=group,
                                      enhanced=False, vision=auto["vision"])
                    if group in benchmarks:
                        later, entry = benchmarks[group]
                        change = comparison(auto, later)
                        if change:
                            entry.update(change=change, versus=data["lora_name"], previous_at=auto["strength"])
                    benchmarks[group] = auto, result[-1]
            elif auto.get("enhanced"):
                result[-1]["enhanced"] = True
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if len(result) >= 8:
            break
    return result


def interrupted(folder):
    """Expose only form fields. The server resolves the full job again when Start is pressed."""
    root = Path(folder).resolve()
    result = []
    try:
        candidates = sorted((root / "Krea2-Resume").glob("*/state.json"), key=lambda p: p.stat().st_mtime,
                            reverse=True)
    except OSError:
        return []
    keys = ("name", "size", "run", "prompts", "depth", "kind", "subject", "vision", "two_way")
    for path in candidates:
        try:
            if not path.resolve().is_relative_to(root) or path.stat().st_size > 128_000:
                continue
            record = json.loads(path.read_text(encoding="utf8"))
            if record.get("state") != "incomplete" or record["fingerprint"][:16] != path.parent.name:
                continue
            setup = record["setup"]
            item = {k: setup[k] for k in keys}
            if setup.get("benchmark"):
                item["benchmark"] = True
                item["benchmark_strength"] = setup.get("benchmark_strength")
            if setup.get("version") == 4:
                item["version"] = 4
                item["enhanced"] = setup.get("enhanced") is True
            if item["size"] not in (768, 1024) or item["kind"] not in SUITES or item["depth"] not in (
                    "quick", "deep", "ultimate"):
                continue
            if not item["run"]:
                if not isinstance(setup["photos"], list) or not 1 <= len(setup["photos"]) <= 12:
                    continue
                item.update({k: setup[k] for k in ("photos", "trigger", "lora", "strength")})
            result.append(item)
        except (KeyError, ValueError, OSError, AttributeError, TypeError):
            continue
        if len(result) == 8:
            break
    return result
