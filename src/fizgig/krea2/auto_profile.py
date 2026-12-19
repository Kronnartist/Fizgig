"""Conservative block search for an already trained Krea 2 person LoRA."""
import html
import math
import os
from pathlib import Path
from statistics import mean
import tempfile

from fizgig.families.block_profile import _thumb, run_ablation


# The first seed proposes changes. These four prompt/seed pairs never drive the search.
SEARCH_SEED = 1234
TEST_SEEDS = (5678, 9012)
MAX_FINALISTS = 3


def _valid(x):
    return x is not None and math.isfinite(x)


def proposals(abl):
    """Use measured removal effects to choose directions. Verify all combinations by rendering."""
    face, plain = (abl["score"][k] for k in ("trigger", "class"))
    if not all(_valid(s["full"]) for s in (face, plain)):
        return []
    effects = []
    for key, label, blocks in abl["windows"]:
        removed = "drop:" + key
        if not all(_valid(s.get(removed)) for s in (face, plain)):
            continue
        identity = face["full"] - face[removed]
        leak = plain["full"] - plain[removed]
        effects.append((identity - leak, identity, leak, label, blocks))
    keep = sorted((e for e in effects if e[0] > .01 and e[1] > .01), reverse=True)
    lower = sorted(e for e in effects if e[0] < -.01 and (e[2] > .01 or e[1] < -.01))
    variants = []
    for up, down, n in ((1.10, 1., 1), (1., .75, 1), (1.10, .75, 1), (1.05, .85, 2), (1., .60, 2)):
        sliders = {b: weight for groups, weight in ((keep, up), (lower, down)) if weight != 1.
                   for _, _, _, _, blocks in groups[:n] for b in blocks}
        if sliders and sliders not in variants:
            variants.append(sliders)
    return variants


def finalists(trials, original):
    """A short screen. Keep different promising trade-offs for independent testing."""
    eligible = [t for t in trials if all(_valid(x) for x in t["screen"])
                and t["screen"][0] >= original[0] - .02 and t["screen"][1] <= original[1] + .02]
    picked = []
    for weight in (0., 1., 3.):
        if not eligible:
            break
        best = max(eligible, key=lambda t: t["screen"][0] - weight * t["screen"][1])
        picked.append(best)
        eligible.remove(best)
    return picked[:MAX_FINALISTS]


def compare(original, actual):
    """No dropping failed views or comparing different seed subsets."""
    if (len(original) != len(actual) or not original
            or any(not _valid(x) for pair in original + actual for x in pair)):
        return {"pass": False, "reason": "Incomplete face measurements"}
    gains = [a[0] - o[0] for o, a in zip(original, actual)]
    leaks = [a[1] - o[1] for o, a in zip(original, actual)]
    face, bleed = mean(gains), mean(leaks)
    worst = min(p[0] for p in actual) - min(p[0] for p in original)
    if face < 0 or worst < 0 or min(gains) < -.02:
        reason = "Likeness fell"
    elif bleed > 0 or max(leaks) > .02:
        reason = "More bleed"
    elif face < .005 and bleed > -.01:
        reason = "Change too small"
    else:
        reason = ""
    return {"pass": not reason, "reason": reason, "face_gain": face, "bleed_change": bleed,
            "worst_gain": worst, "weakest_pair": min(gains), "largest_bleed_increase": max(leaks)}


def winners(trials):
    """One file per distinct winner. No file when the original wins."""
    good = [t for t in trials if t.get("validation", {}).get("pass")]
    if not good:
        return {}
    result = {}
    for role, metric in (
        ("Identity_Max", lambda v: v["face_gain"]),
        ("Balanced", lambda v: v["face_gain"] + v["worst_gain"] - v["bleed_change"]),
        ("Low_Bleed", lambda v: -v["bleed_change"]),
    ):
        best = max(good, key=lambda t: metric(t["validation"]))
        if metric(best["validation"]) > 0:
            result.setdefault(best["id"], []).append(role)
    return result


def _render_pair(engine, state, trigger, plain, seed, size, score, tick, thumbs=None, preview=None):
    values = []
    for text in (f"{trigger}, {plain}", plain):
        image = engine.generate_preview(state, seed=seed, prompt=text, width=size, height=size)
        values.append(score(image))
        thumb = _thumb(image)
        if thumbs is not None:
            thumbs.append(thumb)
        if preview:
            preview("class" if text == plain else "trigger", f"Seed {seed}", thumb)
        tick()
    return values


def _scoring(engine, job):
    import numpy as np
    from PIL import Image
    from fizgig.face_utils import FaceEmbedder

    spec, size = job["auto"], job["size"]
    scale = spec["strength"]
    face = FaceEmbedder("adaface")

    def vector(image):
        embedding, info = face.embed_with_landmarks(image.convert("RGB"))
        return embedding if info.get("count") == 1 else None

    refs = []
    for i, path in enumerate(job["baselines"], 1):
        with Image.open(path) as photo:
            from PIL import ImageOps
            v = vector(ImageOps.exif_transpose(photo))
        if v is None:
            raise ValueError(f"Subject photo {i} needs exactly one detectable face.")
        refs.append(v)
    if len(refs) != 3:
        raise ValueError("Auto needs three subject photos.")
    base = np.stack(refs)

    def score(image):
        v = vector(image)
        return None if v is None else float((base @ v).mean())

    def state_for(weights):
        state = engine.default_state(size, size)
        state.primary_scale = scale
        for block, weight in weights.items():
            state.blocks[block].primary_strength = weight
        return state

    return face, refs, vector, score, state_for


def optimize(engine, job, progress, preview=None):
    """Run in the existing Profiler worker, sharing its loaded pipeline and cancellation."""
    from fizgig.families.block_profile import renders_needed
    spec, size = job["auto"], job["size"]
    scale, controls, trigger = spec["strength"], spec["controls"], spec["trigger"]
    face, refs, vector, score, state_for = _scoring(engine, job)
    # One text encoder load. No cross-image activation reuse during measurements.
    engine.encode([s for c in controls for s in (f"{trigger}, {c}", c)], size=(size, size))
    engine.turbo_preview = False
    engine.int8_attention = False
    total = renders_needed(engine, 1, True) + 10 + 2 * len(TEST_SEEDS) * (len(controls) - 1) * (1 + MAX_FINALISTS)
    budget = total
    done = 0
    stage = "Measuring block groups"

    def tick(*_):
        nonlocal done
        done += 1
        progress(done, total, stage)

    abl = run_ablation(engine, prompt=job["prompt"], class_prompt=job["class_prompt"],
                       seeds=(SEARCH_SEED,), width=size, height=size, embed=vector, baselines=refs,
                       strength=scale, on_progress=tick, on_preview=preview)
    abl["embedder"] = face.label
    original = [abl["score"][k]["full"] for k in ("trigger", "class")]
    trials, thumbs = [], {}
    result = dict(**spec, size=size, screen=original, seeds=list(TEST_SEEDS), trials=trials,
                  thumbs=thumbs, exports=[], renders=done, model=Path(job["plan"]["dit_path"]).name)
    if not all(_valid(x) for x in original):
        result["reason"] = "The original screening pair needs one detectable face in each image."
        return abl, result
    options = proposals(abl)
    total -= (5 - len(options)) * 2
    for i, weights in enumerate(options, 1):
        stage = f"Testing mix {i} of {len(options)}"
        values = _render_pair(engine, state_for(weights), trigger, controls[0], SEARCH_SEED, size, score, tick, preview=preview)
        trials.append(dict(id=i, blocks=weights, screen=values))
    result["renders"] = done
    _validate(engine, job, result, progress, preview, state_for, score, budget)
    return abl, result


def _validate(engine, job, result, progress, preview, state_for, score, budget):
    """Fix the baseline before opening a candidate. Only unscorable originals get a replacement."""
    from fizgig.families.workbench import PRIMARY
    size, scale, trigger = job["size"], result["strength"], result["trigger"]
    pairs = [(p, seed) for p in result["controls"][1:] for seed in result["seeds"]]
    chosen = finalists(result["trials"], result["screen"])
    done, thumbs = result["renders"], result["thumbs"]
    cost = 2 * len(pairs)
    total = min(budget, done + cost * (len(chosen) + int("original" not in result)))

    def tick():
        nonlocal done
        done += 1
        result["renders"] = done
        progress(done, total, stage)

    def measure(label):
        thumbs[label] = []
        state = state_for({})
        return [_render_pair(engine, state, trigger, text, seed, size, score, tick, thumbs[label], preview)
                for text, seed in pairs]

    stage = "Validating original"
    if "original" not in result:
        result["original"] = measure("Original")
    baseline = result["original"]
    for i, values in enumerate(baseline):
        if all(_valid(x) for x in values) or not chosen:
            continue
        prompt, old_seed = pairs[i]
        # A fixed schedule, before comparing mixes. Never replace a scored pair.
        for seed in (3456 + i, 7890 + i):
            if done + 2 + cost > budget:
                break
            stage = "Retrying missing original face"
            chosen = chosen[:(budget - done - 2) // cost]
            total = done + 2 + len(chosen) * cost
            result.setdefault("retries", []).append(dict(pair=i, previous=old_seed, replacement=seed))
            images = []
            baseline[i] = _render_pair(engine, state_for({}), trigger, prompt, seed, size, score, tick, images, preview)
            thumbs["Original"][2*i:2*i+2] = images
            pairs[i] = (prompt, seed)
            old_seed = seed
            if all(_valid(x) for x in baseline[i]):
                break
    result["pair_seeds"] = [seed for _, seed in pairs]
    if not all(_valid(x) for pair in baseline for x in pair):
        result["reason"] = "Original validation incomplete. No exports."
        return
    chosen = chosen[:(budget - done) // cost]
    total = done + len(chosen) * cost

    source = Path(job["lora"])
    destination = source.parent / "AutoProfiler"
    if not chosen:
        result["reason"] = "No promising block changes. Keep the original."
        return
    destination.mkdir(exist_ok=True)
    # Test the actual baked files, including rounding, with neutral sliders. Only publish winners.
    with tempfile.TemporaryDirectory(prefix=".checking-", dir=job.get("scratch") or destination) as scratch:
        candidates = {}
        for t in chosen:
            path = Path(scratch) / f"mix-{t['id']}.pending"
            summary = engine.save_repaired(str(path), state_for(t["blocks"]), include_donor=False)
            if (summary["dropped_blocks"] or set(summary["rescaled_blocks"]) != set(t["blocks"])
                    or summary["use_at"] != scale):
                raise ValueError("Baked block settings did not match the trial. No exports.")
            candidates[t["id"]] = path
        expected = set(engine.primary_block_ids)
        try:
            for t in chosen:
                label = f"Mix {t['id']}"
                stage = "Validating " + label
                if not engine.swap_primary_weights(str(candidates[t["id"]])) or set(engine.primary_block_ids) != expected:
                    raise ValueError("Could not reload the candidate with the original block layout.")
                engine.net.set_enabled(PRIMARY, True)
                t["scores"] = measure(label)
                t["validation"] = compare(baseline, t["scores"])
        finally:
            if not engine.swap_primary_weights(str(source)):
                raise ValueError("Failed to restore original checkpoint in the worker.")
        approved = winners(chosen)
        if approved:
            folder = Path(tempfile.mkdtemp(prefix=f"{source.stem}-", dir=destination))
            for i, roles in approved.items():
                target = folder / f"{source.stem}_{roles[0]}.safetensors"
                candidates[i].rename(target)
                result["exports"].append(dict(path=str(target), roles=roles, mix=i))
        else:
            result["reason"] = "No mix passed the validation checks. Keep the original."


def report_html(data):
    esc = html.escape
    parts = ['<section class="card"><h2>Krea 2 Auto Profiler</h2>',
             f'<p>{esc(data["source"])} &middot; Epoch {data["epoch"]} &middot; '
             f'<b>Load at {data["strength"]:.2f}</b> &middot; {data["size"]} px &middot; '
             f'{data["renders"]} images &middot; {esc(data["model"])}</p>']
    if data.get("reason"):
        parts.append(f'<p><b>{esc(data["reason"])}</b></p>')
    for item in data["exports"]:
        names = " / ".join(role.replace("_", " ") for role in item["roles"])
        parts.append(f'<p><b>Mix {item["mix"]} &middot; {esc(names)}</b><br>'
                     f'<code style="overflow-wrap:anywhere">{esc(item["path"])}</code></p>')
    parts.append('<p>Higher face gain and lower bleed change are better. Each change compares the same '
                 'prompt and seed against the original LoRA. Bleed measures resemblance without the trigger. '
                 'A dash means a face could not be scored. Check the images before choosing a file.</p>')
    if data.get("retries"):
        parts.append("<p>A missing face in the original required a replacement seed before testing mixes. "
                     "All mixes use the same final seeds. See the comparisons below.</p>")
    if data["trials"]:
        parts.append('<table><tr><th>Mix</th><th>Block multipliers</th><th>Face gain</th>'
                     '<th>Weakest view gain</th><th>Bleed change</th><th>Result</th></tr>')
        for t in data["trials"]:
            changes = ", ".join(f"{esc(k)} &times; {v:g}" for k, v in t["blocks"].items())
            v = t.get("validation", {})
            decision = (v.get("reason") or "Passed") if v else "Screened out"
            values = "".join(f'<td>{v[k]:+.3f}</td>' if k in v else "<td>&mdash;</td>"
                             for k in ("face_gain", "worst_gain", "bleed_change"))
            parts.append(f'<tr><td>{t["id"]}</td><td>{changes}</td>{values}<td>{esc(decision)}</td></tr>')
        parts.append("</table>")
    if data["thumbs"]:
        parts.append('<h3>Fresh seed comparisons</h3><p>Each pair shows trigger on, then off. '
                     'Review facial detail, expression and whether the setting follows the prompt.</p>')
        scores = {"Original": data["original"], **{f"Mix {t['id']}": t["scores"]
                  for t in data["trials"] if "scores" in t}}
        for i, prompt in enumerate(data["controls"][1:]):
            parts.append(f'<h4>{esc(prompt)}</h4>')
            for j, seed in enumerate(data["seeds"]):
                index = i * len(data["seeds"]) + j
                if data.get("pair_seeds"):
                    seed = data["pair_seeds"][index]
                parts.append(f'<details{" open" if j == 0 else ""}><summary>Seed {seed}</summary>'
                             '<div style="display:flex;gap:12px;overflow:auto">')
                for label, images in data["thumbs"].items():
                    parts.append(f'<div><b>{esc(label)}</b><div style="display:flex;gap:3px">')
                    for k, similarity in enumerate(scores[label][index]):
                        s = f"{similarity:.3f}" if similarity is not None else "&mdash;"
                        caption = "Trigger" if k == 0 else "No trigger"
                        parts.append(f'<div><img width="154" alt="{caption}" '
                                     f'src="data:image/jpeg;base64,{images[2 * index + k]}"><br>{caption} {s}</div>')
                    parts.append('</div></div>')
                parts.append('</div></details>')
    parts.append('</section>')
    return "".join(parts)



class LiveReport:
    """Replace the same local page until the final comparison takes its place."""
    def __init__(self, path, job):
        self.path = Path(path)
        self.title = html.escape(Path(job["lora"]).stem)
        self.detail = f'{job["size"]} px &middot; Load at {job["auto"]["strength"]:.2f}'
        self.previews = []
        self.stage = ""

    def preview(self, kind, label, jpeg):
        self.previews = self.previews[-5:] + [("Trigger" if kind == "trigger" else "No trigger", label, jpeg)]

    def pair(self, original, current, prompt, label, row):
        similarity = row["similarity"]
        subject = f"{similarity:.3f}" if similarity is not None else "unscored"
        detail = "Without trigger" if row["plain"] else "With trigger"
        margin = f" &middot; Margin {row['margin']:+.3f}" if row["margin"] is not None else ""
        self.detail = (f"{detail} &middot; Seed {row['seed']} &middot; {html.escape(prompt)}"
                       f"<br>Prompt {row['prompt']:.3f}{margin} &middot; Reference {subject}")
        self.previews = []
        if original and original != current:
            self.previews.append(("Original", "Same prompt and seed", original))
        self.previews.append(("Current", label, current))

    def update(self, text, done=0, total=0, *, stopped=False):
        if stopped and self.stage:
            text = self.stage + " · " + text
        self.stage = text
        refresh = '' if stopped else '<meta http-equiv="refresh" content="4">'
        value = f'value="{done}" max="{total}"' if total else ''
        cards = ''.join(f'<figure><img alt="Preview" src="data:image/jpeg;base64,{jpeg}">'
                        f'<figcaption>{kind}<br>{html.escape(label)}</figcaption></figure>'
                        for kind, label, jpeg in self.previews)
        page = f"""<!doctype html><meta charset="utf-8">{refresh}
<title>Auto Profiler | {self.title}</title><style>
body{{background:#0e141c;color:#ecf2ff;margin:6vh auto;padding:0 5%;max-width:990px;font:16px/1.5 system-ui}}
small{{color:#62dfce;letter-spacing:.14em}}h1{{margin:.4em 0 .1em;overflow-wrap:anywhere}}
progress{{width:100%;height:15px;accent-color:#62dfce}}section{{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(235px,1fr))}}
figure{{margin:0;background:#1b2633;border-radius:12px;overflow:hidden}}img{{width:100%}}figcaption{{padding:10px 14px}}
footer{{color:#9eafc4;margin:18px 0}}</style>
<small>FIZGIG &nbsp; / &nbsp; KREA 2 AUTO PROFILER</small>
<h1>{self.title}</h1>{self.detail}<h2>{html.escape(text)}</h2>
{'' if stopped else f'<progress {value}></progress>'}
<footer>{'Stopped.' if stopped else 'Updates every 4 seconds. The final report will appear here.'}
 Trials can intentionally weaken blocks or omit the trigger.</footer>
<section>{cards}</section>"""
        tmp = self.path.with_suffix(".tmp")
        try:
            tmp.write_text(page, encoding="utf8")
            os.replace(tmp, self.path)
        except OSError:
            # A viewer may briefly lock the preview on Windows. Retry on the next frame.
            pass
