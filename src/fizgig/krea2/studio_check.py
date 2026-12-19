"""Optional multi-epoch Studio check. Selection prompts never enter the final audit."""
from html import escape

SEEDS = (8431, 17239, 46061)
PAIRS = [
    ("Clothing", "a waist-up photo of a {subject} outdoors wearing a yellow raincoat",
     "a waist-up photo of a {subject} outdoors wearing a purple raincoat"),
    ("Pose", "a close side profile of a {subject} in a train station",
     "a close front-facing portrait of a {subject} in a train station"),
]

# Group related details by scene. The changed attribute is always checked in both directions.
TESTS = [
    ("Framing", "a {subject} in a blue jacket standing outdoors, {detail}",
     "close-up portrait", "waist-up with waist visible",
     [("Clothing", "wearing a blue jacket", "wearing a red jacket"),
      ("Setting", "outdoors", "indoors")]),
    ("Expression", "a {subject} in a white shirt in a greenhouse, {detail}",
     "smiling", "serious expression",
     [("Setting", "surrounded by plants", "in a bare room"),
      ("Clothing", "wearing a white shirt", "wearing a dark shirt")]),
    ("Pose", "a {subject} wearing a straw hat, {detail}, overlooking the sea",
     "side profile", "front-facing",
     [("Accessory", "wearing a straw hat", "bare head"), ("Setting", "ocean", "forest")]),
    ("Light", "portrait of a {subject} by a window holding a red mug in {detail}",
     "golden sunlight", "cool blue light",
     [("Object", "holding a mug", "empty hands"), ("Color", "red mug", "blue mug")]),
]


def setup(spec):
    import re
    subject = spec["subject"]
    seen = {" ".join(t.casefold().split()) for s in spec["scenes"] for t in (s["prompt"], s["contrast"])}
    trigger = re.compile(r"(?<!\w)" + re.escape(spec["trigger"]) + r"(?!\w)", re.I)

    def pair(group, name, first, second, fixed=()):
        index = len(group)
        for i, (a, b) in enumerate(((first, second), (second, first))):
            key = " ".join(a.casefold().split())
            if key in seen or trigger.search(a):
                raise ValueError("A V4 check overlaps the trigger or a user scene. Change the subject or prompts.")
            seen.add(key)
            row = dict(category=name, prompt=a, contrast=b)
            if i:
                row["reverse_of"] = index
            if fixed:
                row["details"] = [dict(category=k, prompt=x, contrast=y) for k, x, y in fixed]
            group.append(row)

    spec["screen_scenes"] = []
    for name, a, b in PAIRS:
        pair(spec["screen_scenes"], name, a.format(subject=subject), b.format(subject=subject))
    spec["audit_start"] = len(spec["scenes"])
    for name, template, a, b, fixed in TESTS[:{"quick": 2, "deep": 3, "ultimate": 4}[spec["depth"]]]:
        pair(spec["scenes"], name, template.format(subject=subject, detail=a),
             template.format(subject=subject, detail=b), fixed)


def select(runs, scenes):
    """Require an actual paired improvement over the Lab pick at its own strength before switching."""
    from .prompt_profile import compare
    base, current = runs[:2]
    for trial in runs[1:]:
        trial["reasons"] = []
        if trial["metrics"] is None:
            trial["reasons"].append("Incomplete views")
            continue
        if any(row.get("copy") for row in trial["rows"]):
            trial["reasons"].append("Possible training photo copy")
        if base["metrics"]:
            trial["leakage"] = trial["metrics"]["bleed"] - base["metrics"]["bleed"]
            trial["prompt_delta"] = trial["metrics"]["prompt"] - base["metrics"]["prompt"]
        else:
            trial["reasons"].append("Incomplete base controls")
        if trial is not current:
            trial["reasons"].extend(compare(current["rows"], trial["rows"], scenes)["reasons"])
    eligible = [r for r in runs[1:] if not r["reasons"]]

    def value(r):
        s = r["metrics"]
        return s["similarity"] + .25 * s["weakest"] + 2 * s["prompt"] + s["margin"] - .25 * s["bleed"]
    return max(eligible, key=value, default=current)


def check_epochs(engine, job, data, render, state, live):
    from .prompt_profile import summary
    from fizgig.families.workbench import PRIMARY
    scenes = data["screen_scenes"]
    tasks = [(i, seed, plain) for start in range(0, len(scenes), 2) for seed in SEEDS
             for i in (start, start+1) for plain in (False, True)]
    candidates = job["checkpoints"]
    original = job["lora"]
    loaded = original
    expected = set(engine.primary_block_ids)
    runs = data["studio"] = []

    def load(path):
        nonlocal loaded
        if path != loaded:
            if not engine.swap_primary_weights(path) or set(engine.primary_block_ids) != expected or engine.is_model_eq():
                raise ValueError("Studio comparison requires matching Krea 2 LoRA layouts.")
            engine.net.set_enabled(PRIMARY, True)
            loaded = path

    for c in [dict(epoch=0, path=original, strength=0., role="LoRA off")] + candidates:
        load(c["path"])
        label = "Studio E" + str(c["epoch"]) if c["epoch"] else "LoRA off"
        thumbs = data["thumbs"][label] = []
        rows = render(state(c["strength"], {}), tasks, label, thumbs, baseline=not c["epoch"], pool=scenes)
        if not c["epoch"]:
            # Retry only a missing face in the LoRA-off control. Freeze the replacement
            # seed for both directions and both trigger states before trying any epoch.
            for j in range(0, len(tasks), 4):
                if all(x["valid"] for x in rows[j:j+4]):
                    continue
                group = [(i, seed+100000, plain) for i, seed, plain in tasks[j:j+4]]
                data.setdefault("studio_retries", []).append(dict(scene=tasks[j][0], seed=tasks[j][1]))
                pictures = []
                retry = render(state(0., {}), group, "LoRA off retry", pictures, baseline=True, pool=scenes)
                thumbs[j:j+4], rows[j:j+4], tasks[j:j+4] = pictures, retry, group
        runs.append(dict(epoch=c["epoch"], role=c["role"], label=label, scale=c["strength"],
                         metrics=summary(rows), rows=rows))
        if len(runs) == 2 and not all(run["metrics"] for run in runs):
            break
    chosen = select(runs, scenes)
    data["studio_epoch"] = chosen["epoch"]
    pick = next(c for c in candidates if c["epoch"] == chosen["epoch"])
    load(pick["path"])
    if live:
        live.title = escape("Studio comparison · " + chosen["label"])
    return pick


def report(data):
    runs = data.get("studio")
    if not runs:
        return ""
    def score(n):
        return "—" if n is None else f"{n:.4f}"

    out = ['<h3>Studio checkpoint comparison</h3>',
           f'<p>Search source E{data["studio_epoch"]}. Four scenes, three seeds, each with and without the trigger. '
           'Leakage is the change in no-trigger similarity relative to LoRA off. Lower is better. '
           f'Checked {data["indexed"]} of {data["dataset_size"]} photos for near copies.</p>',
           '<div style="overflow:auto"><table><tr><th>Source</th><th>Strength</th><th>Identity</th>'
           '<th>Weakest</th><th>Prompt</th><th>Leakage</th><th>Screen</th></tr>']
    for r in runs:
        metrics = r["metrics"] or {}
        reasons = " / ".join(r.get("reasons", []))
        if not reasons:
            reasons = ("Control" if r["metrics"] else "Incomplete control") if not r["epoch"] else "Eligible"
        out.append(f'<tr><td>{escape(r["label"])} · {escape(r["role"])}</td><td>{r["scale"]:.2f}</td>'
                   f'<td>{score(metrics.get("similarity"))}</td><td>{score(metrics.get("weakest"))}</td>'
                   f'<td>{score(metrics.get("prompt"))}</td><td>{score(r.get("leakage"))}</td>'
                   f'<td>{escape(reasons)}</td></tr>')
    out.append("</table></div>")
    if data.get("studio_retries"):
        out.append(f'<p>Retried {len(data["studio_retries"])} incomplete base pairs. All checkpoints used the '
                   'same replacement seeds for those pairs.</p>')
    for j, row in enumerate(runs[0]["rows"]):
        scene = data["screen_scenes"][row["scene"]]
        mode = "No trigger" if row["plain"] else "Trigger"
        out.append(f'<details><summary>{mode} · {row["seed"]} · {escape(scene["prompt"])}</summary>'
                   '<div style="display:flex;gap:10px;overflow:auto">')
        for r in runs:
            pic = data["thumbs"][r["label"]][j]
            x = r["rows"][j]
            warn = " · Possible copy of " + escape(x["copy"]) if x.get("copy") else ""
            out.append(f'<div>{escape(r["label"])}<br><img loading="lazy" width="196" alt="Studio preview" '
                       f'src="data:image/jpeg;base64,{pic}"><br>ID {score(x["similarity"])} · '
                       f'Prompt {score(x["prompt"])}{warn}</div>')
        out.append("</div></details>")
    return "".join(out)
