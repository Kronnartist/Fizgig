"""A fixed 30-scene identity benchmark for Studio. Never tunes or exports an adapter."""
from collections import Counter
from html import escape
from pathlib import Path
import re
from statistics import mean

from .profile_journal import _digest, _file

# Deliberately separate from the adaptive search and final audit. Keep a pair on one seed.
VERSION = 1
PAIRS = [
    ("Head turn", "a {subject} at a bus stop, {x}", "facing the camera", "in side profile"),
    ("Expression", "a {subject} in a gray sweater with {x}", "a broad grin", "a deep frown"),
    ("Eyewear", "a portrait of a {subject} {x} in a bright kitchen", "wearing round glasses", "without glasses"),
    ("Hair", "a headshot of a {subject} with {x} in a white room", "short curly hair", "long straight hair"),
    ("Clothing", "a {subject} under an arch in {x}", "a striped shirt", "a polka dot shirt"),
    ("Color", "a waist-up photo of a {subject} wearing {x} by a river", "a pink sweater", "an orange sweater"),
    ("Background", "a {subject} standing in {x}, face clearly visible", "a bakery", "a flower shop"),
    ("Lighting", "a cinematic portrait of a {subject} lit by {x}", "blue neon", "a golden lantern"),
    ("Framing", "{x} of a {subject} in a long red coat at a station", "a headshot", "a full-length photo"),
    ("Pose", "a {subject} {x} on a rooftop, looking at the camera", "with arms crossed", "waving one hand"),
    ("Props", "a {subject} holding {x} on a balcony", "a small bouquet", "a chessboard"),
    ("Weather", "a {subject} on a bridge in {x}", "heavy snowfall", "bright sunshine"),
    ("Style", "{x} of a {subject} in a beret", "a charcoal sketch", "a color film photograph"),
    ("Action", "a {subject} in a workshop {x}, face visible", "sewing fabric", "carving wood"),
    ("Composition", "a {subject} in a purple jacket holding a lemon, {x} in the background",
     "a red sailboat", "a green tractor"),
]
SEEDS = {"quick": (11483,), "deep": (11483, 29009), "ultimate": (11483, 29009, 70657)}


def configure(job, options, subject):
    spec = job["auto"]
    if options.get("kind", "person") != "person":
        raise ValueError("The identity benchmark needs a single-person LoRA.")
    if options.get("benchmark_strength") is not None:
        value = options["benchmark_strength"]
        if (options.get("input") == "file" or type(value) not in (int, float) or not 0 < value <= 2):
            raise ValueError("Test a Lab strength above 0 and at most 2.")
        spec.update(strength=float(value), benchmark_strength=float(value))
    trigger = re.compile(r"(?<!\w)" + re.escape(spec["trigger"]) + r"(?!\w)", re.I)
    scenes = []
    for category, pattern, left, right in PAIRS:
        a, b = [pattern.format(subject=subject, x=detail) for detail in (left, right)]
        if trigger.search(a) or trigger.search(b):
            raise ValueError("A benchmark control contains the trigger. Use a distinct trigger and a plain subject.")
        scenes.extend([dict(category=category, prompt=a, contrast=b),
                       dict(category=category, prompt=b, contrast=a, reverse_of=len(scenes))])
    spec.update(version=3, benchmark=VERSION, kind="person", scenes=scenes, subject=subject, two_way=True,
                audit_start=0, depth=options.get("depth", "quick"), resume=options.get("resume", True) is True,
                vision=options.get("vision", True) is True)
    job.update(prompt=f"{spec['trigger']}, {scenes[0]['prompt']}", class_prompt=scenes[0]["prompt"])
    return job


def cohort(job, index):
    """Exclude adapter and scale. Metadata changes to a model invalidate comparisons."""
    spec = job["auto"]
    return _digest(dict(version=VERSION, size=job["size"], plan=job["plan"], settings=job.get("settings"),
                        models=[_file(p) for k, p in sorted(job["plan"].items()) if k.endswith("_path") and p],
                        pictures=[_file(p, True)[-1] for p in job["baselines"]], copies=index,
                        scenes=spec["scenes"], seed=SEEDS[spec["depth"]], trigger=spec["trigger"],
                        vision=spec["vision"]))


def comparison(previous, current):
    """Pair the identical scene and seed. Never infer a quality gain by losing difficult faces."""
    if not previous.get("cohort") or previous["cohort"] != current.get("cohort"):
        return None
    def active(data):
        rows = [r for r in data["rows"] if r["on"] and not r["plain"]]
        m = {(r["scene"], r["seed"]): r for r in rows}
        if len(rows) != len(m) or len(m) != data["overall"]["total"]:
            return {}
        return m

    before, after = active(previous), active(current)
    if not before or before.keys() != after.keys():
        return None
    def leakage(data):
        plain = {(r["scene"], r["seed"], r["on"]): r for r in data["rows"] if r["plain"] and r["valid"]}
        return {(i, s): r["similarity"] - plain[i, s, False]["similarity"]
                for (i, s, on), r in plain.items() if on and (i, s, False) in plain}

    a0, b0 = leakage(previous), leakage(current)
    bleed = [b0[k] - a0[k] for k in a0 if k in b0 and k in before]
    pairs = [(before[k], after[k]) for k in before]
    identity = [b["similarity"] - a["similarity"] for a, b in pairs if a["valid"] and b["valid"]]
    return dict(paired=len(identity), identity=mean(identity) if identity else None,
                leakage=mean(bleed) if bleed else None, leak_count=len(bleed),
                fit=mean(b["prompt"] - a["prompt"] for a, b in pairs),
                lost_faces=sum(a["valid"] and not b["valid"] for a, b in pairs),
                lost=sum(a.get("vision") == "match" and b.get("vision") != "match" for a, b in pairs),
                gained=sum(a.get("vision") != "match" and b.get("vision") == "match" for a, b in pairs))


def summarize(rows, scenes):
    """Compare only paired observations. Missing faces stay visible in the denominator."""
    by_key = {(r["scene"], r["seed"], r["plain"], r["on"]): r for r in rows}
    keys = {(i, seed) for i, seed, _, _ in by_key}
    if {i for i, _ in keys} != set(range(len(scenes))) or not keys or len(rows) != len(by_key) or not all((i, s, plain, on) in by_key
            for i, s in keys for plain in (False, True) for on in (False, True)):
        raise ValueError("Unmatched benchmark observations.")
    def avg(vals):
        return mean(vals) if vals else None

    def measure(group):
        active = [by_key[i, s, False, True] for i, s in group]
        base = [by_key[i, s, False, False] for i, s in group]
        ref = [r["similarity"] for r in active if r["valid"]]
        leakage, lift = [], []
        for i, s in group:
            off, on = (by_key[i, s, True, enabled] for enabled in (False, True))
            triggered = by_key[i, s, False, True]
            if triggered["valid"] and on["valid"]:
                lift.append(triggered["similarity"] - on["similarity"])
            if off["valid"] and on["valid"]:
                leakage.append(on["similarity"] - off["similarity"])
        base_losses = sum(by_key[i, s, True, False]["valid"] and not by_key[i, s, False, False]["valid"]
                          for i, s in group)
        votes = Counter(r.get("vision") for r in active)
        paired = [(r.get("vision"), b.get("vision")) for r, b in zip(active, base)]
        return dict(total=len(group), faces=len(ref), identity=avg(ref), weakest=min(ref, default=None),
                    base_losses=base_losses,
                    lift=avg(lift), lift_count=len(lift), fit=avg([r["prompt"] for r in active]),
                    fit_delta=avg([r["prompt"]-b["prompt"] for r, b in zip(active, base)]),
                    margin=avg([r["margin"] for r in active]), leakage=avg(leakage), leak_count=len(leakage),
                    confirmed=votes["match"], uncertain=votes["uncertain"], conflict=votes["alternative"],
                    lost=sum(a != "match" and b == "match" for a, b in paired),
                    gained=sum(a == "match" and b != "match" for a, b in paired),
                    copies=sum(bool(r.get("copy")) for r in active))

    return dict(overall=measure(sorted(keys)), groups={category: measure(sorted(k for k in keys
                if scenes[k[0]]["category"] == category)) for category in dict.fromkeys(s["category"] for s in scenes)})


def run(engine, job, progress, live, scorer, judge=None):
    import gc
    import hashlib
    from .dataset_review import CopyIndex
    from .profile_runtime import Runtime
    from .profile_final import _picture
    from .prompt_profile import complete
    from fizgig.families.block_profile import _thumb
    spec, size = job["auto"], job["size"]
    scenes, seeds = spec["scenes"], SEEDS[spec["depth"]]
    photos = CopyIndex(job["training_folder"]) if job.get("training_folder") else None
    if photos:
        job["photo_signature"] = [photos.names, hashlib.sha256(photos.images.tobytes()).hexdigest()]
    rows, images = [], []
    data = dict(spec, size=size, model=Path(job["plan"]["dit_path"]).name, rows=rows, thumbs=images, probes=[],
                renders=0, use_at=spec["strength"], exports=[], indexed=len(photos.names) if photos else 0,
                cohort=cohort(job, job.get("photo_signature")), references=scorer.views)
    runtime = Runtime(engine, job, data)
    journal = runtime.journal
    total = len(scenes) * len(seeds) * 4
    engine.turbo_preview = False
    engine.int8_attention = False
    done = False
    try:
        runtime.prepare([s for scene in scenes for s in
                        (scene["prompt"], spec["trigger"] + ", " + scene["prompt"])], size)
        def measure(img, scene, i, seed, on, plain):
            r = scorer(img, scene)
            r.update(valid=complete(r, scene), scene=i, seed=seed, on=on, plain=plain,
                     copy=photos.match(img) if photos and on else None)
            return r, _thumb(img, 320)

        def collect(pending):
            resolve, key, cached, label = pending
            row, thumb = resolve()
            if journal and not cached:
                journal.save(key, row, thumb)
            original = images[-2] if row["on"] else None
            rows.append(row)
            images.append(thumb)
            if live:
                live.pair(original, thumb, scenes[row["scene"]]["prompt"], label, row)
            data["renders"] += 1
            progress(data["renders"], total, ("Resumed | " if cached else "") + label)

        pending = None
        for seed in seeds:
            for i, scene in enumerate(scenes):
                for enabled in (False, True):
                    state = engine.default_state(size, size)
                    state.primary_scale = spec["strength"] if enabled else 0.
                    label = scene["category"] + (" · LoRA on" if enabled else " · LoRA off")
                    for plain in (False, True):
                        key = journal.key(i, seed, plain, label, state.primary_scale, {}, None) if journal else None
                        cached = journal.read(key) if journal else None
                        if cached:
                            resolve = lambda pair=cached: pair
                        else:
                            text = ("" if plain else spec["trigger"] + ", ") + scene["prompt"]
                            image = runtime.generate(state, seed, text, size)
                            resolve = runtime.score(measure, image, scene, i, seed, enabled, plain)
                        if pending:
                            collect(pending)
                        pending = resolve, key, bool(cached), label
        if pending:
            collect(pending)
        if spec["vision"]:
            runtime.contexts.clear()
            if judge is None:
                import torch
                from .vision_judge import VisionJudge
                engine.reset()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                judge = VisionJudge(job["plan"]["text_encoder_path"], reuse=True)
            count = 0
            for row, image in zip(rows, images):
                if row["plain"]:
                    continue
                row["vision"] = judge.check(_picture(image), scenes[row["scene"]])
                count += 1
                progress(total, total, f"Verifying details {count}/{total//2}")
        data.update(summarize(rows, scenes))
        stats = data["overall"]
        data["reason"] = (f'Benchmark only · {stats["faces"]}/{stats["total"]} faces measured. '
                          + (f'{stats["confirmed"]}/{stats["total"]} details confirmed. ' if spec["vision"] else "")
                          + "No files exported.")
        done = True
        return data
    finally:
        runtime.close(done)


def report_html(data):
    def num(x):
        return f"{x:.4f}" if x is not None else "—"
    def cells(s):
        vision = (f'{s["confirmed"]}/{s["total"]} · {s["uncertain"]} unclear · {s["lost"]} lost · '
                  f'{s["gained"]} gained') if data["vision"] else "Off"
        return (f'<td>{s["faces"]}/{s["total"]}</td><td>{num(s["identity"])}</td>'
                f'<td>{num(s["weakest"])}</td><td>{num(s["fit"])}</td><td>{num(s["fit_delta"])}</td>'
                f'<td>{num(s["lift"])} ({s["lift_count"]}/{s["total"]})</td>'
                f'<td>{num(s["leakage"])} ({s["leak_count"]}/{s["total"]})</td><td>{vision}</td>')
    m = data["telemetry"]
    p = [f'<section class="card"><h2>Identity benchmark · {data["size"]} px · {data["renders"]} images</h2>',
         f'<p>{escape(data["model"])} · Strength {data["strength"]:.2f} · {m["generated"]} new · {m["cache_hits"]} resumed · '
         f'{m["seconds"]:.1f} s · Comparison group {data["cohort"][:10]}</p>',
         '<p>Fixed scenarios, identical seeds. Identity uses detected faces only. Compare coverage before scores. '
         'Prompt change uses the same triggered prompt without the adapter as its baseline. '
         'Trigger effect measures the change in resemblance when adding the trigger to the active LoRA. '
         'Leakage measures extra resemblance without the trigger. Lower leakage is better. '
         'Lost and gained details are relative to the base image. Review uncertain decisions visually.</p>',
         (f'<p>{data["overall"]["copies"]} possible full-frame copies among triggered samples. '
          f'Checked {data["indexed"]} training photos.</p>' if data["indexed"] else '<p>Training photo check unavailable.</p>'),
         '<div style="overflow:auto"><table><tr><th>Test</th><th>Faces</th><th>Identity</th><th>Weakest</th>'
         '<th>Prompt</th><th>Change</th><th>Trigger effect (coverage)</th><th>Leakage (coverage)</th><th>Vision details</th></tr>']
    for label, result in [("All", data["overall"]), *data["groups"].items()]:
        p.append(f'<tr><td>{escape(label)}</td>{cells(result)}</tr>')
    p.append('</table></div>')
    overall = data["overall"]
    if overall.get("base_losses"):
        p.append(f'<p>With the LoRA off, adding the trigger lost a scorable face in '
                 f'{overall["base_losses"]}/{overall["total"]} scenes. Check the base model and prompt wording '
                 'before attributing these changes to training.</p>')
    if overall["faces"] < overall["total"]:
        missed = [escape(name) for name, s in data["groups"].items() if s["faces"] < s["total"]]
        p.append("<p>Check missing or ambiguous faces before comparing identity · " + ", ".join(missed) + "</p>")
    if data["vision"] and overall["confirmed"] < overall["total"]:
        missed = [escape(name) for name, s in data["groups"].items() if s["confirmed"] < s["total"]]
        p.append("<p>Review conflicting or uncertain details · " + ", ".join(missed) + "</p>")
    for j in range(0, len(data["rows"]), 4):
        row = data["rows"][j]
        scene = data["scenes"][row["scene"]]
        p.append(f'<details><summary>{escape(scene["category"])} · {escape(scene["prompt"])} · Seed {row["seed"]}</summary>'
                 '<div style="display:flex;gap:10px;overflow:auto">')
        for k in (j, j+2, j+1, j+3):
            r = data["rows"][k]
            label = ("LoRA on" if r["on"] else "LoRA off") + (" · No trigger" if r["plain"] else " · Trigger")
            p.append(f'<div>{label}<br><img loading="lazy" width="216" alt="{label}" '
                     f'src="data:image/jpeg;base64,{data["thumbs"][k]}"><br>Face {num(r["similarity"])}'
                     f'<br>Prompt {num(r["prompt"])} · {escape(r.get("vision",""))}'
                     + (" · Possible copy" if r.get("copy") else "") + "</div>")
        p.append('</div></details>')
    p.append("</section>")
    return "".join(p)
