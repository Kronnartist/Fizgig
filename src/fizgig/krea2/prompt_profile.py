"""Krea 2 Auto Profiler V2. Search on two scenes, judge saved files on separate scenes."""
from collections import defaultdict
import math
from pathlib import Path
import re
from statistics import mean
import tempfile

from fizgig.families.block_profile import _thumb, ablation_order, windows
from fizgig.krea2.identity import face_view

# Search seeds, validation seeds, rounds, new trials per round, maximum finalists.
DEPTHS = {
    "quick": ((1234,), (7919,), 1, 8, 3),
    "deep": ((1234,), (7919, 1543), 3, 12, 3),
    "ultimate": ((1234, 887), (7919, 1543, 6379), 5, 18, 5),
}


class Scorer:
    """OpenCLIP for the scene and alternatives, AdaFace or visual similarity for the references."""
    def __init__(self, job):
        import numpy as np
        import torch
        from PIL import Image, ImageOps
        from fizgig.krea2.lab import Clip

        self.clip = Clip()
        self.face = None
        if job["auto"]["kind"] == "person":
            from fizgig.face_utils import FaceEmbedder
            self.face = FaceEmbedder("adaface")
        self.text = {}
        for i, scene in enumerate(job["auto"]["scenes"], 1):
            for text in (scene["prompt"], scene["contrast"]):
                if text and text not in self.text:
                    # The CLIP tokenizer otherwise silently truncates the requested details.
                    tokens = self.clip.tokenize([text], context_length=78)
                    if tokens[0, -1].item() != 0:
                        raise ValueError(f"Shorten scene {i} or its alternative to fit the CLIP token limit.")
                    with torch.no_grad():
                        self.text[text] = self.clip.model.encode_text(tokens[:, :77], normalize=True)[0].cpu().numpy()
            if scene["contrast"] and np.allclose(self.text[scene["prompt"]], self.text[scene["contrast"]]):
                raise ValueError(f"Scene {i} and its alternative look identical to the prompt scorer.")

        refs = defaultdict(list)
        for i, path in enumerate(job["baselines"], 1):
            with Image.open(path) as photo:
                image = ImageOps.exif_transpose(photo).convert("RGB")
                if self.face:
                    v, info = self.face.embed_with_landmarks(image)
                    if v is None or info.get("count") != 1:
                        raise ValueError(f"Reference {i} needs one clear face. Use visual mode for non-human subjects.")
                    refs[face_view(info.get("landmarks"))].append(v)
                else:
                    refs["visual"].append(self._image(image))
        if not refs:
            raise ValueError("Provide reference images.")
        self.views = {k: len(v) for k, v in refs.items()}
        # Give each represented view equal weight regardless of how many similar photos were supplied.
        self.reference = np.stack([np.mean(items, axis=0) for items in refs.values()])

    def _image(self, image):
        import torch
        with torch.no_grad():
            pixels = self.clip.preprocess(image).unsqueeze(0)
            return self.clip.model.encode_image(pixels, normalize=True)[0].cpu().numpy()

    def __call__(self, image, scene):
        image = image.convert("RGB")
        visual = self._image(image)
        prompt = float(visual @ self.text[scene["prompt"]])
        margin = prompt - float(visual @ self.text[scene["contrast"]]) if scene["contrast"] else None
        embedding, view, background = visual, "visual", False
        if self.face:
            embedding, info = self.face.embed_with_landmarks(image)
            view = face_view(info.get("landmarks"))
            if info.get("count") != 1:
                background = info.get("count", 0) > 1 and info.get("second_area_ratio", 1.) <= .04
                if not background:
                    embedding = None
        similarity = float((self.reference @ embedding).mean()) if embedding is not None else None
        return dict(prompt=prompt, margin=margin, similarity=similarity, view=view, background=background)


def complete(row, scene):
    keys = ("prompt", "similarity", "margin") if scene["contrast"] else ("prompt", "similarity")
    return all(row.get(k) is not None and math.isfinite(row[k]) for k in keys)


def summary(rows):
    """An invalid view disqualifies the whole set. Never average only the easy pictures."""
    if not rows or not all(r["valid"] for r in rows):
        return None
    main = [r for r in rows if not r["plain"]]
    controls = [r for r in rows if r["plain"]]
    contrasts = [r["margin"] for r in main if r["margin"] is not None]
    return dict(prompt=mean(r["prompt"] for r in main),
                margin=mean(contrasts) if contrasts else None,
                similarity=mean(r["similarity"] for r in main),
                weakest=min(r["similarity"] for r in main),
                bleed=mean(r["similarity"] for r in controls) if controls else None)


def _pose_lost(text, old, new):
    if re.search(r"\b(side profile|profile view)\b", text, re.I):
        return old in ("profile", "three-quarter") and (new == "front" or old == "profile" and new != old)
    if re.search(r"\bthree[- ]quarter\b", text, re.I):
        return old == "three-quarter" and new != old
    if re.search(r"\b(front[- ]facing|facing the camera)\b", text, re.I):
        return old == "front" and new != old
    return False


def responses(rows, scenes):
    """Average opposite margins for one seed. A fixed preference for one caption cancels out."""
    margins = {(r["scene"], r["seed"]): r["margin"] for r in rows if not r["plain"]}
    pairs = {}
    for (i, seed), margin in margins.items():
        first = scenes[i].get("reverse_of")
        if first is not None and (first, seed) in margins:
            other = margins[first, seed]
            if margin is not None and other is not None:
                pairs[first, seed] = (other + margin) / 2
    return pairs


def compare(original, candidate, scenes):
    """Strict validation on matched prompt/seed pairs. Neither subject gain nor bleed buys a prompt loss."""
    def keys(rows):
        return [(r["scene"], r["seed"], r["plain"]) for r in rows]

    invalid = dict(passed=False, reasons=["Incomplete or unmatched measurements"])
    if (not original or keys(original) != keys(candidate)
            or len(set(keys(original))) != len(original)
            or {(i, s, not plain) for i, s, plain in keys(original)} != set(keys(original))
            or any(not complete(r, scenes[r["scene"]]) for r in original + candidate)):
        return invalid
    ref, new = summary(original), summary(candidate)
    if not ref or not new:
        return invalid
    delta = {k: new[k] - ref[k] for k in ref if ref[k] is not None}
    reasons = []

    def fail(why):
        if why not in reasons:
            reasons.append(why)

    if any("reverse_of" in scene for scene in scenes):
        old_response, new_response = responses(original, scenes), responses(candidate, scenes)
        seeds = defaultdict(set)
        for row in original:
            seeds[row["scene"]].add(row["seed"])
        for i, scene in enumerate(scenes):
            if "reverse_of" in scene and (not seeds[i] or seeds[i] != seeds[scene["reverse_of"]]):
                return invalid
        if not new_response or new_response.keys() != old_response.keys():
            return invalid
        delta["response"] = mean(new_response.values()) - mean(old_response.values())
        if mean(new_response.values()) <= 0 or delta["response"] < 0:
            fail("Weak or reduced response to changed prompts")
        if any(old_response[k] > 0 >= v for k, v in new_response.items()):
            fail("Lost a previously correct two-way response")
    if delta["prompt"] < 0:
        fail("Mean prompt fit fell")
    if delta.get("margin", 0) < 0:
        fail("Mean advantage over the alternative fell")
    for a, b in zip(original, candidate):
        if b["prompt"] < a["prompt"] - .01:
            fail("A scene lost prompt fit")
        if a["margin"] is not None:
            if b["margin"] < a["margin"] - .01 or a["margin"] > 0 >= b["margin"]:
                fail("An alternative gained ground")
        if not a["plain"]:
            if _pose_lost(scenes[a["scene"]]["prompt"], a["view"], b["view"]):
                fail("A requested head angle was lost")
            if b["similarity"] < a["similarity"] - .02:
                fail("A subject view regressed")
        elif b["similarity"] > a["similarity"] + .025:
            fail("A no-trigger view picked up the subject")
    if delta["similarity"] < 0 or delta["weakest"] < -.01:
        fail("Subject fidelity fell")
    if delta["bleed"] > .01:
        fail("More resemblance without the trigger")
    if delta["prompt"] < .002 and delta["similarity"] < .005 and delta.get("margin", 0) < .004:
        fail("Change too small")
    return dict(passed=not reasons, reasons=reasons, delta=delta)


def normalize(weights, norms):
    """Separate block redistribution from global strength using the actual update norms."""
    power = sum(v ** 2 for v in norms.values())
    after = sum((v * weights.get(k, 1.)) ** 2 for k, v in norms.items())
    if not power or not after:
        raise ValueError("This LoRA has no measurable block updates.")
    factor = math.sqrt(power / after)
    return {k: round(weights.get(k, 1.) * factor, 6) for k in norms
            if round(weights.get(k, 1.) * factor, 6) != 1.}


def strength_grid(scale):
    return sorted({round(max(.1, min(2., s)), 3) for s in (1., scale * .9, scale + .1, scale + .2)}
                  - {scale})


def _screen_value(score, base):
    # Use a softer constraint in the search. Only the separate comparison can allow publication.
    p = score["prompt"] - base["prompt"]
    c = (score["margin"] or 0) - (base["margin"] or 0)
    s = score["similarity"] - base["similarity"]
    return p + .5 * c + .24 * s + min(0., p) + .4 * min(0., s)


def _variants(probes, trials, base, norms, scale, index, count):
    """Estimate useful directions from local probes and refine the best measured combinations."""
    available = [p for p in probes if p["metrics"]]
    if not available:
        return
    priority = lambda t: _screen_value(t["metrics"], base)
    pool = sorted((t for t in trials if t["metrics"]), key=priority, reverse=True)
    down = sorted(available, key=priority)
    seen = {(t["scale"], tuple(sorted(t["blocks"].items()))) for t in trials}
    strength = next((t["scale"] for t in pool if not t["blocks"]), scale)
    step = .12 / (1 + index * .5)
    for n in range(count * 5):
        parent = pool[(n // 3) % min(3, len(pool))] if index and pool else None
        starting = parent["blocks"] if parent else {}
        width = min(len(down), 1 + (n // 3) % 4)
        offset = (n // 12) % len(down)
        groups = [down[(offset + j) % len(down)] for j in range(width)]
        lower = [down[-1 - (offset + j) % len(down)] for j in range(width)]
        changes = dict(starting)
        for direction, subset in ((1, groups if n % 3 != 1 else []), (-1, lower if n % 3 != 0 else [])):
            for group in subset:
                for b in group["ids"]:
                    changes[b] = max(.65, min(1.45, changes.get(b, 1.) + direction * step))
        weights = normalize(changes, norms)
        use = (scale, strength, parent["scale"] if parent else scale)[(n // 3 + n) % 3]
        key = (use, tuple(sorted(weights.items())))
        if weights and key not in seen:
            seen.add(key)
            yield use, weights
            count -= 1
            if not count:
                break



def optimize(engine, job, stats, progress, live, scorer=None):
    """Run in the normal Studio worker. Only the best reloaded candidate may be published."""
    from fizgig.families.workbench import PRIMARY

    spec, size = job["auto"], job["size"]
    scale, scenes, trigger = spec["strength"], spec["scenes"], spec["trigger"]
    search, test, rounds, per_round, limit = DEPTHS[spec["depth"]]
    ids = ablation_order(engine)
    norms = {b: stats["blocks"][b]["norm"] for b in ids if b in stats["blocks"]}
    if not ids or set(norms) != set(engine.primary_block_ids):
        raise ValueError("The loaded block map differs from the LoRA weights. Check the model family.")
    groups = ([(label, blocks) for _, label, blocks in windows(engine)] if spec["depth"] == "quick"
              else [(b, [b]) for b in ids])
    scorer = scorer or Scorer(job)
    engine.turbo_preview = False
    engine.int8_attention = False
    engine.encode([text for scene in scenes for text in
                   (f"{trigger}, {scene['prompt']}", scene["prompt"])], size=(size, size))
    grid = strength_grid(scale)
    screening = [(i, seed) for i in (0, 1) for seed in search]
    validation = [(i, seed) for i in range(2, len(scenes)) for seed in test]
    total = (1 + len(groups) + len(grid) + rounds * per_round) * len(screening) + 2 * len(validation) * (1 + limit)
    probes, trials, thumbs = [], [], {}
    data = dict(**spec, size=size, model=Path(job["plan"]["dit_path"]).name, renders=0, exports=[],
                probes=probes, trials=trials, thumbs=thumbs, references=scorer.views, use_at=scale)
    originals = {}

    def state(use, weights):
        s = engine.default_state(size, size)
        s.primary_scale = use
        for b, w in weights.items():
            s.blocks[b].primary_strength = w
        return s

    def render(s, i, seed, plain, label, save=None, baseline=False):
        scene = scenes[i]
        text = scene["prompt"] if plain else f"{trigger}, {scene['prompt']}"
        image = engine.generate_preview(s, seed=seed, prompt=text, width=size, height=size)
        row = scorer(image, scene)
        row.update(scene=i, seed=seed, plain=plain, valid=complete(row, scene))
        thumb = _thumb(image, 320)
        if save is not None:
            save.append(thumb)
        key = i, seed, plain
        if baseline:
            originals[key] = thumb
        if live:
            live.pair(originals.get(key), thumb, scene["prompt"], label, row)
        data["renders"] += 1
        progress(data["renders"], total, label)
        return row

    def screen(use, weights, label, baseline=False):
        s = state(use, weights)
        rows = [render(s, i, seed, False, label, baseline=baseline) for i, seed in screening]
        return summary(rows)

    base = data["screen"] = screen(scale, {}, "Original", True)
    if not base:
        data["reason"] = "Unscorable search scene. Check the first two prompts and references."
        return data

    for name, blocks in groups:
        weights = normalize(dict.fromkeys(blocks, .75), norms)
        metrics = screen(scale, weights, f"Testing {name}")
        probes.append(dict(label=name, ids=blocks, metrics=metrics))

    def trial(use, weights, stage):
        number = len(trials) + 1
        metrics = screen(use, weights, f"{stage} | Trial {number}")
        trials.append(dict(id=number, blocks=weights, scale=use, metrics=metrics))

    for use in grid:
        trial(use, {}, f"Strength {use:.2f}")
    for index in range(rounds):
        variants = list(_variants(probes, trials, base, norms, scale, index, per_round))
        total -= (per_round - len(variants)) * len(screening)
        for use, weights in variants:
            trial(use, weights, f"Round {index + 1} of {rounds}")

    ranked = sorted((t for t in trials if t["metrics"]),
                    key=lambda t: _screen_value(t["metrics"], base), reverse=True)
    # Always include the best unmodified strength. Use the same strength as a control for each finalist.
    neutral = {t["scale"]: t for t in ranked if not t["blocks"]}
    chosen = list(neutral.values())[:1]
    for t in ranked:
        if len(chosen) >= limit:
            break
        if t["blocks"] and (t["scale"] == scale or t["scale"] in neutral):
            chosen.append(t)
    for t in chosen.copy():
        if t["scale"] != scale and neutral[t["scale"]] not in chosen:
            chosen.append(neutral[t["scale"]])
    if not chosen:
        data["reason"] = "No complete screen. Keep the original."
        return data
    total = data["renders"] + 2 * len(validation) * (1 + len(chosen))
    original, thumbs["Original"] = [], []
    # If either direction has an invalid face, retry the whole group so both directions keep one seed.
    reverse = {s["reverse_of"]: i for i, s in enumerate(scenes) if "reverse_of" in s}
    for i, seed in validation:
        if "reverse_of" in scenes[i]:
            continue
        group = [i, reverse[i]] if i in reverse else [i]
        for attempt in range(2):
            s = state(scale, {})
            images = []
            rows = [render(s, j, seed, plain, "Checking original", images, True)
                    for j in group for plain in (False, True)]
            if all(row["valid"] for row in rows):
                break
            if attempt == 0:
                data.setdefault("retries", []).append(dict(scene=i, seed=seed))
                seed += 100000
                total += len(rows)
        original.extend(rows)
        thumbs["Original"].extend(images)
    data["original"] = original
    data["baseline"] = summary(original)
    if data["baseline"] is None:
        data["reason"] = "A validation pair could not be scored after retry. No files exported."
        return data

    source = Path(job["lora"])
    dest = Path(job.get("export_root") or source.parent) / "AutoProfiler"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=job.get("scratch") or dest, prefix=".testing-") as scratch:
        candidates = {}
        for t in chosen:
            if t["blocks"]:
                pending = Path(scratch) / f"trial-{t['id']}.pending"
                saved = engine.save_repaired(str(pending), state(t["scale"], t["blocks"]), include_donor=False)
                if (saved["dropped_blocks"] or set(saved["rescaled_blocks"]) != set(t["blocks"])
                        or saved["use_at"] != t["scale"]):
                    raise ValueError("Unexpected block settings in the export. No files published.")
                candidates[t["id"]] = pending
        try:
            # Finish all unmodified comparisons on the original before swapping any weights.
            for t in sorted(chosen, key=lambda t: bool(t["blocks"])):
                title = f"Trial {t['id']}"
                if t["blocks"]:
                    if (not engine.swap_primary_weights(str(candidates[t["id"]]))
                            or set(engine.primary_block_ids) != set(ids)):
                        raise ValueError("Reloaded LoRA did not match the source layout.")
                    engine.net.set_enabled(PRIMARY, True)
                thumbs[title] = []
                s = state(t["scale"], {})
                rows = [render(s, r["scene"], r["seed"], r["plain"], f"Checking {title}", thumbs[title])
                        for r in original]
                t.update(rows=rows, tested=summary(rows), validation=compare(original, rows, scenes))
                if t["blocks"] and t["scale"] != scale:
                    control = neutral[t["scale"]]
                    test_at_scale = compare(control["rows"], rows, scenes)
                    t.update(control=control["id"], at_scale=test_at_scale)
                    if not test_at_scale["passed"]:
                        t["validation"]["passed"] = False
                        t["validation"]["reasons"].append(f"No clear win over strength alone (trial {control['id']})")
        finally:
            if candidates and not engine.swap_primary_weights(str(source)):
                raise ValueError("Worker could not restore the original LoRA.")
        passing = [t for t in chosen if t["validation"]["passed"]]
        if not passing:
            data["reason"] = "Keep the original. No candidate passed the prompt and subject checks."
            return data
        best = max(passing, key=lambda t: (t["tested"]["prompt"], t["tested"]["margin"] or 0.,
                                           t["tested"]["similarity"], -t["tested"]["bleed"]))
        data.update(winner=best["id"], use_at=best["scale"])
        if best["blocks"]:
            folder = Path(tempfile.mkdtemp(prefix=source.stem + "-", dir=dest))
            target = folder / f"{source.stem}_Prompt.safetensors"
            candidates[best["id"]].rename(target)
            data["exports"].append(dict(path=str(target), roles=["Prompt"], mix=best["id"]))
        else:
            data["reason"] = "Strength alone won. Use the original file at the recommended strength."
    return data



def report_html(data):
    """Side-by-side evidence for each decision. Keep photos out of the machine-readable sidecar."""
    from html import escape

    def number(x):
        return f"{x:.4f}" if x is not None else "&mdash;"

    def cells(summary):
        return "".join(f"<td>{number((summary or {}).get(key))}</td>"
                       for key in ("prompt", "margin", "similarity", "weakest", "bleed"))

    winner = data.get("winner")
    decision = f"Trial {winner}" if winner else "Keep the original"
    views = ", ".join(f"{count} {name}" for name, count in data["references"].items())
    parts = ['<section class="card"><h2>Auto Profiler V2 &middot; Prompt adherence</h2>',
             f'<p>{escape(data["source"])} &middot; {escape(data["model"])} &middot; {data["size"]} px '
             f'&middot; {data["renders"]} renders &middot; {escape(data["depth"])}</p>',
             f'<h3>{decision} &middot; Load at {data["use_at"]:.3f}</h3>',
             f'<p>References &middot; {escape(views)}. Trigger &middot; {escape(data["trigger"])}</p>']
    if data.get("reason"):
        parts.append(f'<p>{escape(data["reason"])}</p>')
    for item in data["exports"]:
        parts.append(f'<p>Block changes are baked in. Use neutral sliders.</p>'
                     f'<code style="overflow-wrap:anywhere">{escape(item["path"])}</code>')
    parts.append('<p>Prompt fit uses OpenCLIP with the trigger left out of the scoring text. '
                 'A positive margin favors the requested scene over its alternative. Higher reference similarity '
                 'is better with the trigger and lower is better without it. Review the images for exact details. '
                 'These scores cannot verify every instruction.</p>')
    if data["kind"] != "person":
        parts.append('<p>Visual similarity uses the full image and can reflect shared backgrounds or content.</p>')
    if data.get("retries"):
        parts.append('<p>An unscorable original needed a replacement seed. Every candidate used the same final seeds.</p>')
    if data.get("original"):
        parts.append('<div style="overflow:auto"><table><tr><th>Validation</th><th>Strength</th><th>Prompt fit</th>'
                     '<th>Margin</th><th>Reference</th><th>Weakest</th><th>No trigger</th><th>Decision</th></tr>'
                     f'<tr><td>Original</td><td>{data["strength"]:.3f}</td>{cells(data["baseline"])}<td>Baseline</td></tr>')
        tested = [t for t in data["trials"] if "validation" in t]
        for t in tested:
            why = " / ".join(t["validation"]["reasons"]) or ("Selected" if winner == t["id"] else "Passed")
            typ = "Blocks" if t["blocks"] else "Strength only"
            parts.append(f'<tr><td>{t["id"]} &middot; {typ}</td><td>{t["scale"]:.3f}</td>'
                         f'{cells(t["tested"])}<td>{escape(why)}</td></tr>')
        parts.append("</table></div>")
        if data.get("two_way"):
            parts.append('<h3>Did the image follow the change?</h3><p>With the trigger present, each pair '
                         'uses one seed. A positive response means the images collectively favor their matching '
                         'descriptions over the swapped descriptions. A fixed preference for either description '
                         'cancels out. Check both images to confirm.</p>')
            for name, rows in [("Original", data["original"])] + [(f"Trial {t['id']}", t["rows"]) for t in tested]:
                pairs = responses(rows, data["scenes"])
                if pairs and all(r["valid"] for r in rows):
                    parts.append(f'<p><b>{name}</b> &middot; {sum(v > 0 for v in pairs.values())} of '
                                 f'{len(pairs)} positive &middot; Mean response {number(mean(pairs.values()))}</p>')
            first = {(r["scene"], r["seed"]): j for j, r in enumerate(data["original"]) if not r["plain"]}
            for (i, seed), j in first.items():
                scene = data["scenes"][i]
                if "reverse_of" not in scene:
                    continue
                left = first[scene["reverse_of"], seed]
                parts.append(f'<details><summary>Seed {seed} &middot; {escape(scene["contrast"])} '
                             f'&harr; {escape(scene["prompt"])}</summary>')
                for name in ["Original"] + [f"Trial {t['id']}" for t in tested]:
                    parts.append(f'<p><b>{name}</b></p><div style="display:flex;gap:10px">')
                    for index in (left, j):
                        parts.append(f'<img loading="lazy" style="width:min(46%,320px)" alt="{name}" '
                                     f'src="data:image/jpeg;base64,{data["thumbs"][name][index]}">')
                    parts.append("</div>")
                parts.append("</details>")
        parts.append('<h3>Review the matched scenes</h3><p>The two search prompts are excluded. Each row uses '
                     'the same prompt and seed. A dash means no measurement. An asterisk marks a small background face.</p>')
        for j, row in enumerate(data["original"]):
            scene = data["scenes"][row["scene"]]
            with_trigger = not row["plain"]
            title = "With trigger" if with_trigger else "No trigger"
            parts.append(f'<details{" open" if j == 0 else ""}><summary>{title} &middot; Seed {row["seed"]} '
                         f'&middot; {escape(scene["prompt"])}</summary>')
            if scene["contrast"]:
                parts.append(f'<p>Alternative &middot; {escape(scene["contrast"])}</p>')
            parts.append('<div style="display:flex;gap:10px;overflow:auto">')
            for label, r in [("Original", row)] + [(f"Trial {t['id']}", t["rows"][j]) for t in tested]:
                photo = data["thumbs"][label][j]
                parts.append(f'<div><b>{label}</b><br><img loading="lazy" width="224" alt="{label}" '
                             f'src="data:image/jpeg;base64,{photo}"><br>Prompt {number(r["prompt"])}'
                             f'<br>Margin {number(r["margin"])}<br>Reference {number(r["similarity"])}'
                             f'<br>{escape(r["view"])}{" *" if r["background"] else ""}</div>')
            parts.append('</div></details>')
    parts.append('<details><summary>Search results and block settings</summary>')
    if data.get("screen"):
        parts.append('<p>Each probe lowers one group to 75% before matching the original update magnitude. '
                     'Positive changes below mean reducing that group helped on the two search prompts.</p>'
                     '<table><tr><th>Group</th><th>Prompt change</th><th>Reference change</th></tr>')
        for probe in data["probes"]:
            cells_html = ""
            for k in ("prompt", "similarity"):
                delta = probe["metrics"][k] - data["screen"][k] if probe["metrics"] else None
                color = "#75dbc1" if delta is not None and delta > 0 else "#faac91"
                cells_html += f'<td style="color:{color}">{number(delta)}</td>'
            parts.append(f'<tr><td>{escape(probe["label"])}</td>{cells_html}</tr>')
        parts.append("</table>")
        for t in data["trials"]:
            settings = ", ".join(f"{escape(b)} {w:.4f}" for b, w in t["blocks"].items()) or "Original sliders"
            parts.append(f'<details><summary>Trial {t["id"]} &middot; {t["scale"]:.3f} &middot; '
                         f'Prompt {number((t["metrics"] or {}).get("prompt"))}</summary>{settings}</details>')
    parts.append("</details></section>")
    return "".join(parts)
