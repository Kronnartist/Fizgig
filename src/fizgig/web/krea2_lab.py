"""Web-facing Krea 2 dataset review, experiment plans and history. No GPU work in the web server."""
import itertools
import re
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from fizgig.dataset.masks import folder_names, mask_for
from fizgig.families import form, launch
from fizgig.krea2.lab import pictures
from fizgig.krea2.checkpoints import diagnostics, performance


def inspect_dataset(folder, values, trigger):
    if not folder or not Path(folder).is_dir():
        raise ValueError("Choose an image folder on Start first.")
    files = pictures(folder)
    if not files:
        raise ValueError("No images at the top level. Choose the folder containing the photos.")
    ext = str(values.get("DATASET_CAPTION_EXT") or ".txt").strip()
    if not ext.startswith(".") or not ext[1:].isalnum():
        raise ValueError("Choose a caption extension like .txt.")
    target = float(values.get("DATASET_MEGAPIXELS") or 1)
    if not 0 < target <= 64:
        raise ValueError("Check the target megapixels.")
    trigger = (trigger or str(values.get("CAPTION_TRIGGER_WORD") or "")).strip(" ,").casefold()
    issues = {k: [] for k in ("unreadable", "small", "similar", "missing", "trigger", "long", "mask")}
    from fizgig.krea2.dataset_review import mask_warning
    names = folder_names(folder)
    masked = 0
    hashes, captions, ratios = {}, Counter(), Counter()
    for path in files:
        try:
            with Image.open(path) as im:
                w, h = im.size
                if im.getexif().get(274) in (5, 6, 7, 8):
                    w, h = h, w
                im.draft("L", (256, 256))
                tiny = ImageOps.exif_transpose(im).convert("L").resize((9, 8))
                pixels = tiny.tobytes()
        except (OSError, ValueError, Image.DecompressionBombError):
            issues["unreadable"].append(path.name)
            continue
        ratios["portrait" if h > w else "landscape" if w > h else "square"] += 1
        sidecar = mask_for(path, names)
        if sidecar:
            masked += 1
            warning = mask_warning(sidecar, (w, h))
            if warning:
                issues["mask"].append(f"{path.name} ({warning})")
        if w * h < target * 1e6:
            issues["small"].append(path.name)
        key = sum((pixels[i] > pixels[i + 1]) << i for i in range(72) if i % 9 != 8)
        if key in hashes:
            issues["similar"].append(f"{path.name} / {hashes[key]}")
        else:
            hashes[key] = path.name
        try:
            caption = path.with_suffix(ext).read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError):
            caption = ""
        if not caption:
            issues["missing"].append(path.name)
            continue
        caption = " ".join(caption.casefold().split())
        captions[caption] += 1
        if trigger and not re.search(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", caption):
            issues["trigger"].append(path.name)
        if len(caption.split()) > 150:
            issues["long"].append(path.name)
    advice = {
        "mask": "Review masks for coverage, disconnected regions and image size. Separate areas can be intentional.",
        "unreadable": "Repair or remove unreadable images before caching.",
        "small": f"Below {target:g} MP. Check detail at native size before increasing resolution.",
        "similar": "Possible repeats by visual hash. Compare these pairs before removing anything.",
        "missing": "Missing, empty or unreadable captions. Describe pose, lighting, clothes and setting.",
        "trigger": "Check the subject trigger in these captions.",
        "long": "Long captions. Put the trigger and distinguishing details first and trim boilerplate.",
    }
    rows = [{"count": len(names), "note": advice[k], "examples": names[:5]} for k, names in issues.items() if names]
    if len(ratios) == 1 and sum(ratios.values()) >= 5:
        rows.append(dict(count=sum(ratios.values()), note="One orientation. Try a different framing in Samples.", examples=[]))
    repeated = sum(n - 1 for n in captions.values())
    if repeated:
        rows.append(dict(count=repeated, note="Repeated caption text. Describe what varies between images.", examples=[]))
    return {"total": len(files), "masked": masked, "mask_issues": len(issues["mask"]), "ratios": ratios, "issues": rows}


def export_subset(folder, names, ext, root):
    """Copy only top-level reviewed images and sidecars to a new, private directory."""
    if not folder or not Path(folder).is_dir() or not isinstance(names, list) or not names:
        raise ValueError("Select at least one image in the reviewed folder.")
    if not isinstance(ext, str) or ext.lower() not in (".txt", ".caption", ".cap", ".json"):
        raise ValueError("Use .txt, .caption, .cap or .json captions for a subset.")
    source = Path(folder).resolve()
    if Path(root).resolve().is_relative_to(source):
        raise ValueError("Select an individual dataset folder before exporting a subset.")
    allowed = {p.name: p for p in pictures(source)}
    files = folder_names(source)
    copies = set()
    stems = set()
    for name in names:
        if not isinstance(name, str) or name not in allowed:
            raise ValueError("Photo missing or invalid. Review the folder again.")
        image = allowed[name]
        if image.stem.casefold() in stems:
            raise ValueError(f"Two selections share a caption name. Select just one version of {image.stem}.")
        stems.add(image.stem.casefold())
        copies.add(image)
        caption = files.get(image.with_suffix(ext).name.lower())
        if caption:
            copies.add(source / caption)
        mask = mask_for(image, files)
        if mask:
            copies.add(Path(mask))
    if any(not p.is_file() or p.is_symlink() or p.resolve().parent != source for p in copies):
        raise ValueError("Subset export requires regular local files inside the reviewed folder.")
    Path(root).mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix="Krea2-curated-", dir=root))
    try:
        for path in copies:
            shutil.copyfile(path, target / path.name)
    except OSError:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return {"folder": str(target), "count": len(stems), "sidecars": len(copies) - len(stems)}


def trials(desc, values, grid):
    if (form._kind(desc, values) != "standard" or str(values.get("NETWORK_TYPE", "")).startswith("LoKR")
            or values.get("RESUME_TRAINING") or values.get("__continue") or values.get("FAMILY_FT_CONTINUE")):
        raise ValueError("Use a fresh standard Krea 2 LoRA for experiments.")
    if launch.automagic(values) or launch.prodigy(values):
        raise ValueError("Choose a rate-controlled optimizer such as Muon for this sweep.")
    name = str(values.get("LORA_NAME") or "").strip()
    if not name:
        raise ValueError("Give the experiment a LoRA name.")
    if str(values.get("SAMPLE_SEED", "")).strip() == "0" and values.get("SAMPLE_ENABLED"):
        raise ValueError("Set a fixed Samples seed so the experiments can be compared.")
    ranks = list(dict.fromkeys(int(n.strip()) for n in str(grid.get("ranks", "")).split(",")))
    rates = list(dict.fromkeys(float(n.strip()) for n in str(grid.get("rates", "")).split(",")))
    areas = grid.get("areas")
    allowed = {name: i for i, (name, _, _) in enumerate(desc.train_areas)}
    if not isinstance(areas, list) or not areas or any(a not in allowed for a in areas):
        raise ValueError("Select at least one Krea 2 block group.")
    epochs = int(grid.get("epochs") or 0)
    if any(not 1 <= n <= 256 for n in ranks) or any(not 0 < n <= 0.01 for n in rates) or not 1 <= epochs <= 500:
        raise ValueError("Use ranks 1–256, rates above 0 through 0.01 and 1–500 epochs.")
    layouts = [False, True] if grid.get("compare_attention") is True else [bool(values.get("KREA2_ATTENTION_ONLY"))]
    protection = [False, True] if grid.get("compare_dop") is True else [None]
    if len(protection) > 1 and (values.get("FAMILY_MULTI_PERSON") or values.get("FAMILY_MULTICONCEPT")
                                or launch.lora_reg_on(desc, values)):
        raise ValueError("Use one subject without regularization for the output preservation comparison.")
    if len(ranks) * len(rates) * len(areas) * len(layouts) * len(protection) > 12:
        raise ValueError("Choose at most 12 runs per experiment.")
    out = []
    for rank, lr, area, attn, dop in itertools.product(ranks, rates, dict.fromkeys(areas), layouts, protection):
        rate = format(lr, ".10g")
        label = f"{name}_r{rank}_lr{rate.replace('.', 'p')}_b{allowed[area]}"
        if attn:
            label += "_attn"
        controls = {}
        if dop is not None:
            label += "_dop" if dop else "_plain"
            controls.update(FAMILY_DOP=dop, FAMILY_PEOPLE_MODE=form.PEOPLE_MODES[int(dop)])
        if len(protection) > 1 or len(layouts) > 1:
            controls.update(KREA2_STOP=False, KREA2_OVERNIGHT=False)
        out.append({**values, **controls, "KREA2_ATTENTION_ONLY": attn, "LORA_NAME": label,
                    "NETWORK_DIM": str(rank), "NETWORK_ALPHA": str(rank),
                    "MAX_TRAIN_EPOCHS": str(epochs), "LEARNING_RATE": rate, "ADAPTIVE_LR": False,
                    "TARGET_LAYERS": area, "TRAINING_BLOCKS": {}, "KREA2_PROFILE": True,
                    "LR_SCHEDULER": "constant", "LR_WARMUP_STEPS": "", "KREA2_PER_IMAGE_LR": False,
                    "KREA2_AUTO_RECAPTION": False, "KREA2_WARMUP_LOOK": False,
                    "SAVE_EVERY_N_EPOCHS": "1", "SAVE_LATER": False,
                    "SAMPLE_EVERY_N_EPOCHS": "1", "SAMPLE_LATER": False})
    if len({v["LORA_NAME"] for v in out}) != len(out):
        raise ValueError("Learning rates are too close to distinguish.")
    return out


def plan_grid(body, desc, make_plan, taken):
    folder = body.get("image_folder") or ""
    jobs, summaries = [], []
    for v in trials(desc, body.get("values") or {}, body.get("grid") or {}):
        _, inputs, plan = make_plan("krea2", v, folder)
        problem = "; ".join(plan.problems) or taken(v, inputs)
        name = v["LORA_NAME"]
        if problem:
            raise ValueError(f"{name} — {problem}")
        jobs.append((v, folder, name, inputs["LORA_OUTPUT_DIR"]))
        area = v["TARGET_LAYERS"] + (" · Attention" if v["KREA2_ATTENTION_ONLY"] else " · All modules")
        if v.get("FAMILY_DOP"):
            area += " · DOP"
        summaries.append(dict(name=name, rank=v["NETWORK_DIM"], lr=v["LEARNING_RATE"], area=area,
                              epochs=v["MAX_TRAIN_EPOCHS"]))
    return jobs, summaries


def reports(records):
    result, seen = [], set()
    for rec in records:
        if rec.get("family") != "krea2":
            continue
        name = rec.get("lora")
        if not name or Path(name).name != name or name in (".", ".."):
            continue
        root = Path(rec["output_dir"]) / "krea2_lab" / name
        if root in seen:
            continue
        seen.add(root)
        try:
            data = json.loads((root / "report.json").read_text(encoding="utf8"))
            if data["name"] != name:
                continue
            for row in data["checks"]:
                if "pair" in row:
                    row["pair"] = str(root / f"pair-{int(row['epoch']):06d}.png")
            if "health" not in data:
                from fizgig.krea2.intelligence import health
                data["health"] = {mode: health(data["checks"], mode) for mode in ("turbo", "raw")}
            data["diagnostics"] = diagnostics(data["checks"]) or diagnostics(data["checks"], "raw")
            from fizgig.krea2.coach import timeline, matched
            h = data["health"].get("turbo") or data["health"].get("raw") or {}
            if h.get("latest"):
                data["advice"] = timeline(data["checks"], h["mode"])
                data["matches"] = matched(rec["output_dir"], name, data["checks"], h)
            data["timing"] = performance(data)
            data["result"] = rec.get("result")
            result.append(data)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if len(result) == 24:
            break
    return result
