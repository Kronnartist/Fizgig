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
        spec = job["auto"]
        for i, scene in enumerate(spec["scenes"] + spec.get("screen_scenes", []) + spec.get("probe_scenes", []), 1):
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
        result = dict(prompt=prompt, margin=margin, similarity=similarity, view=view, background=background)
        if self.face and info.get("box"):
            result["box"] = info["box"]
        return result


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


def compare(original, candidate, scenes, *, start=0, require_gain=True):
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

    if any(r.get("copy") for r in candidate):
        fail("Possible training photo copy")
    if any("reverse_of" in scene for scene in scenes[start:]):
        old_response, new_response = responses(original, scenes), responses(candidate, scenes)
        seeds = defaultdict(set)
        for row in original:
            seeds[row["scene"]].add(row["seed"])
        for i, scene in enumerate(scenes[start:], start):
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
    if require_gain and delta["prompt"] < .002 and delta["similarity"] < .005 and delta.get("margin", 0) < .004:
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



def optimize(engine, job, stats, progress, live, scorer=None, judge=None):
    """Run in the normal Studio worker. Closing an interrupted run preserves its journal."""
    from fizgig.krea2.profile_runtime import Runtime
    data = dict(job["auto"])
    copies = None
    if data["version"] == 4:
        import hashlib
        from .dataset_review import CopyIndex
        copies = CopyIndex(job["training_folder"])
        if not copies.names:
            raise ValueError("No readable training photos for V4 copy checks.")
        job["photo_signature"] = [copies.names, hashlib.sha256(copies.images.tobytes()).hexdigest()]
        data.update(indexed=len(copies.names), dataset_size=copies.total)
    runtime = Runtime(engine, job, data)
    completed = False
    try:
        result = _search(engine, job, stats, progress, live, scorer, judge, data, runtime, copies)
        if data.get("studio") and not data.get("recommendations"):
            initial = job["checkpoints"][0]
            if initial["epoch"] != data["studio_epoch"]:
                data.update(epoch=initial["epoch"], use_at=initial["strength"],
                            reason=f"No validated upgrade. Keep Lab E{initial['epoch']}. " + data.get("reason", ""))
        completed = not result.get("retry")
        return result
    finally:
        runtime.close(completed)


def _search(engine, job, stats, progress, live, scorer, judge, data, runtime, copies=None):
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
    stop = spec.get("audit_start", len(scenes))
    extra = spec.get("probe_scenes", [])
    retries = 2 if extra else 1
    runtime.prepare([text for scene in scenes + spec.get("screen_scenes", []) + extra for text in
                     (f"{trigger}, {scene['prompt']}", scene["prompt"])], size)
    grid = strength_grid(scale)
    screening = [(i, seed) for i in (0, 1) for seed in search]
    controls = [(i, search[0]) for i in (0, 1)] if runtime.active and spec["depth"] == "ultimate" else []
    validation = [(i, seed) for i in range(2, stop) for seed in test]
    total = (1 + len(groups) + len(grid) + rounds * per_round) * (len(screening) + len(controls)) + 2 * len(validation) * (1 + limit)
    probes, trials, thumbs = [], [], {}
    audit_cost = 2 * (len(scenes) - stop) * (2 if spec["depth"] == "ultimate" else 1)
    total += audit_cost * (1 + limit)
    if copies:
        from . import studio_check
        total += len(spec["screen_scenes"]) * 2 * len(studio_check.SEEDS) * (1 + len(job["checkpoints"]))
    if extra:
        total += len(extra)*3 + (2*limit+4)*2 + 2*len(validation) + audit_cost
    data.update(size=size, model=Path(job["plan"]["dit_path"]).name, renders=0, exports=[],
                probes=probes, trials=trials, thumbs=thumbs, references=scorer.views, use_at=scale)
    originals = {}

    def state(use, weights):
        s = engine.default_state(size, size)
        s.primary_scale = use
        for b, w in weights.items():
            s.blocks[b].primary_strength = w
        return s

    def measure(image, scene, i, seed, plain):
        row = scorer(image, scene)
        if copies:
            row["copy"] = copies.match(image)
        row.update(scene=i, seed=seed, plain=plain, valid=complete(row, scene))
        return row, _thumb(image, 320)

    def render_group(s, tasks, label, save=None, baseline=False, baked=None, pool=None):
        """One frame of lookahead. The scorer runs on the CPU while the next image renders."""
        nonlocal total
        if label == "LoRA off retry" or (label.startswith("Studio E") and label.endswith(" retry")):
            total += len(tasks)
        journal = runtime.journal
        pool = scenes if pool is None else pool
        rows, pending = [], None

        def collect(item):
            resolve, cache_key, key, hit = item
            row, thumb = resolve()
            if journal and not hit and row["valid"]:
                journal.save(cache_key, row, thumb)
            if save is not None:
                save.append(thumb)
            if baseline:
                originals[key] = thumb
            msg = "Resumed | " + label if hit else label
            if live:
                live.pair(originals.get(key), thumb, pool[key[0]]["prompt"], msg, row)
            data["renders"] += 1
            progress(data["renders"], total, msg)
            rows.append(row)

        weights = {b: v.primary_strength for b, v in s.blocks.items() if v.primary_strength != 1.}
        for i, seed, plain in tasks:
            scene = pool[i]
            text = scene["prompt"] if plain else f"{trigger}, {scene['prompt']}"
            key = i, seed, plain
            cache_label = f"E{data['studio_epoch']} | {label}" if "studio_epoch" in data else label
            cache_key = journal.key(*key, cache_label, s.primary_scale, weights, baked) if journal else None
            cached = journal.read(cache_key) if journal else None
            if cached is None:
                image = runtime.generate(s, seed, text, size)
                resolve = runtime.score(measure, image, scene, i, seed, plain)
            else:
                resolve = lambda pair=cached: pair
            if pending:
                collect(pending)
            pending = resolve, cache_key, key, cached is not None
        if pending:
            collect(pending)
        return rows

    incumbent = None
    if copies:
        pick = studio_check.check_epochs(engine, job, data, render_group, state, live)
        originals.clear()
        chosen_run = next(r for r in data["studio"] if r["epoch"] == pick["epoch"])
        if chosen_run["reasons"]:
            data["reason"] = "Cannot verify the Studio comparison. " + " / ".join(chosen_run["reasons"]) + ". No export."
            if data.get("missing_controls"):
                counts = ", ".join(f'{x["label"]} {x["missing"]}/{x["total"]}' for x in data["missing_controls"])
                data["reason"] += (f" Missing or ambiguous faces · {counts}. "
                                   "Review the pictures and try a more specific prompt subject.")
            if data.get("base_face_losses"):
                data["reason"] += (f' With the LoRA off, adding the trigger lost a scorable face '
                                   f'in {data["base_face_losses"]} matched views.')
            return data
        if pick["path"] != job["lora"]:
            from fizgig.families.block_profile import weight_stats
            incumbent = job["checkpoints"][0]
            selected = weight_stats(engine.desc, pick["path"])
            stats.clear()
            stats.update(selected)
            norms = {b: stats["blocks"][b]["norm"] for b in ids}
            job["lora"] = pick["path"]
            scale = pick["strength"]
            grid = strength_grid(scale)
            data.update(epoch=pick["epoch"], strength=scale, use_at=scale, source=f"Studio screen E{pick['epoch']}")
        progress(data["renders"], total, f"Studio screen complete | Testing E{pick['epoch']}")

    def screen(use, weights, label, baseline=False, pictures=None, observations=None):
        s = state(use, weights)
        rows = render_group(s, [(i, seed, False) for i, seed in screening], label, pictures, baseline)
        if observations is not None:
            observations.extend(rows)
        if controls:
            # Same scene and seed as the first triggered sample. Keep diagnostics tied to triggered photos.
            rows += render_group(s, [(i, seed, True) for i, seed in controls], label + " | No trigger",
                                 baseline=baseline)
        return summary(rows)

    def audit_control():
        """Only check measurability. Nothing from these images is passed to search or finalist selection."""
        nonlocal total
        seeds = (33563, 62171) if spec["depth"] == "ultimate" else (33563,)
        checks = [(i, seed) for i in range(stop, len(scenes), 2) for seed in seeds]
        original_rows, images = [], []
        for i, seed in checks:
            for attempt in range(1+retries):
                saved = []
                tasks = [(j, seed, plain) for j in (i, i + 1) for plain in (False, True)]
                rows = render_group(state(scale, {}), tasks, "Independent check | Original", saved, True)
                if all(r["valid"] for r in rows):
                    break
                if attempt < retries:
                    data.setdefault("retries", []).append(dict(scene=i, seed=seed))
                    seed += 100000
                    total += 4
            original_rows.extend(rows)
            images.extend(saved)
        thumbs["Audit Original"] = images
        result = dict(id=0, label="Original", rows=original_rows, scale=scale, metrics=summary(original_rows))
        if not result["metrics"]:
            row = next(r for r in original_rows if not r["valid"])
            scene = scenes[row["scene"]]
            detail = "without" if row["plain"] else "with"
            data["reason"] = (f'Unscorable independent test after retry. Keep the original. '
                              f'{scene["prompt"]} · {detail} trigger · seed {row["seed"]}.')
        return result

    def final_checks(chosen, candidates, source, dest, passing):
        from fizgig.krea2 import profile_final as final

        nonlocal total
        roles = final.champions(passing)
        # Inspect the strongest unsuccessful attempt for diagnostics too. It cannot be promoted.
        selected = [t for t in chosen if t["id"] in roles]
        if not selected:
            attempt = max((t for t in chosen if t["tested"]),
                          key=lambda t: _screen_value(t["tested"], data["baseline"]), default=None)
            if attempt:
                data["diagnostic_trial"] = attempt["id"]
                selected = [attempt]
        selected_ids = {t["id"] for t in selected} | {t["control"] for t in selected if t.get("control")}
        ordered = sorted((t for t in chosen if t["id"] in selected_ids), key=lambda t: t["id"] in candidates)
        runs = []
        data["audit"] = dict(roles=roles, runs=runs)
        pictures = {}
        audit = dict(runs=runs, pictures=pictures)
        total = data["renders"] + audit_cost * (int(held_out is None) + len(ordered) + int(bool(incumbent)))
        control = held_out if held_out is not None else audit_control()
        runs.append(control)
        pictures["Original"] = thumbs["Audit Original"]
        if not control["metrics"]:
            return
        original_rows = control["rows"]
        tasks = [(r["scene"], r["seed"], r["plain"]) for r in original_rows]
        if incumbent:
            label = f"Lab E{incumbent['epoch']}"
            pictures[label] = thumbs["Audit " + label] = []
            swap(dict(id=-1), {-1: incumbent["path"]})
            try:
                rows = render_group(state(incumbent["strength"], {}), tasks, "Independent check | " + label,
                                    pictures[label])
                runs.append(dict(id=-1, label=label, rows=rows, scale=incumbent["strength"], metrics=summary(rows)))
            finally:
                swap(dict(id=-1), {-1: source})
        try:
            for t in ordered:
                label = f"Trial {t['id']}"
                if t["id"] in candidates:
                    swap(t, candidates)
                pictures[label] = thumbs["Audit " + label] = []
                rows = render_group(state(t["scale"], {}), tasks, "Independent check | " + label,
                                    pictures[label], baked=t.get("blend") or t["blocks"])
                runs.append(dict(id=t["id"], label=label, rows=rows, control=t.get("control"), scale=t["scale"],
                                 metrics=summary(rows)))
        finally:
            if any(t["id"] in candidates for t in ordered) and not engine.swap_primary_weights(str(source)):
                raise ValueError("Could not restore the original LoRA after independent tests.")

        def notice(message):
            progress(data["renders"], total, message)

        if spec["vision"]:
            notice("Checking details with the local vision model")
            runtime.contexts.clear()
            try:
                final.audit_vision(engine, job, audit, notice, judge)
            except Exception as exc:
                data["reason"] = "Vision checks incomplete. No export. " + str(exc)[:200]
                data["retry"] = True
                return
        approved = final.decide(audit, roles, scenes, stop)
        final.publish(data, approved, chosen, candidates, source, dest)

    def swap(t, candidates):
        if (not engine.swap_primary_weights(str(candidates[t["id"]]))
                or set(engine.primary_block_ids) != set(ids)):
            raise ValueError("Reloaded LoRA did not match the source layout.")
        engine.net.set_enabled(PRIMARY, True)

    from fizgig.krea2 import profile_search
    base_images, base_rows = [], []
    base = data["screen"] = screen(scale, {}, "Original", True, base_images, base_rows)
    if not base:
        data["reason"] = "Unscorable search scene. Check the first two prompts and references."
        return data

    original, thumbs["Original"] = [], []

    def read_controls():
        # V3 checks that the original is scorable before spending time on block search.
        # Only the two search prompts guide directions and selection. The audit remains separate.
        nonlocal total
        # If either direction has an invalid face, retry the whole group so both directions keep one seed.
        reverse = {s["reverse_of"]: i for i, s in enumerate(scenes) if "reverse_of" in s}
        for i, seed in validation:
            if "reverse_of" in scenes[i]:
                continue
            group = [i, reverse[i]] if i in reverse else [i]
            for attempt in range(1+retries):
                s = state(scale, {})
                images = []
                tasks = [(j, seed, plain) for j in group for plain in (False, True)]
                rows = render_group(s, tasks, "Checking original", images, True)
                if all(row["valid"] for row in rows):
                    break
                if attempt < retries:
                    data.setdefault("retries", []).append(dict(scene=i, seed=seed))
                    seed += 100000
                    total += len(rows)
            original.extend(rows)
            thumbs["Original"].extend(images)
            if runtime.active and any(not row["valid"] for row in rows):
                break
        data["original"] = original
        data["baseline"] = summary(original)
        if data["baseline"] is not None:
            return True
        failed = next(row for row in original if not row["valid"])
        scene = scenes[failed["scene"]]
        line = scene.get("reverse_of", failed["scene"]) + 1
        direction = "alternative" if "reverse_of" in scene else "prompt"
        detail = "without" if failed["plain"] else "with"
        help_text = ("Try a closer view of one person with a clearly visible face."
                     if spec["kind"] == "person" else "Try a clearer description of the scene.")
        data["reason"] = (f'Unscorable original after retry on line {line}, {direction} {detail} the trigger '
                          f'(seed {failed["seed"]}). {help_text} No files exported.')
        return False

    if runtime.active and not read_controls():
        return data

    held_out = audit_control() if extra else None
    if held_out is not None and not held_out["metrics"]:
        data["audit"] = dict(roles={}, runs=[held_out])
        return data

    for name, blocks in groups:
        weights = normalize(dict.fromkeys(blocks, .75), norms)
        images = []
        metrics = screen(scale, weights, f"Testing {name}", pictures=images)
        probe = dict(label=name, ids=blocks, metrics=metrics)
        if runtime.active:
            probe["regions"] = profile_search.regions(base_images, images, [r.get("box") for r in base_rows])
        probes.append(probe)

    def trial(use, weights, stage):
        number = len(trials) + 1
        metrics = screen(use, weights, f"{stage} | Trial {number}")
        trials.append(dict(id=number, blocks=weights, scale=use, metrics=metrics))

    for use in grid:
        trial(use, {}, f"Strength {use:.2f}")
    propose = profile_search.directions if runtime.active else _variants
    for index in range(rounds):
        variants = list(propose(probes, trials, base, norms, scale, index, per_round))
        total -= (per_round - len(variants)) * (len(screening) + len(controls))
        for use, weights in variants:
            trial(use, weights, f"Round {index + 1} of {rounds}")

    if runtime.active:
        neutral = {t["scale"]: t for t in trials if t["metrics"] and not t["blocks"]}
        chosen = profile_search.finalists(trials, base, scale, limit)
        if extra:
            from . import profile_enhanced as enhanced
            tasks = [(i, 48673, False) for i in range(len(extra))]
            original_probe = render_group(state(scale, {}), tasks, "Edit probes | Original",
                                          baseline=True, pool=extra)
            data["effects"] = []
            for probe in enhanced.plan(probes, base):
                weights = normalize(dict.fromkeys(probe["ids"], .75), norms)
                rows = render_group(state(scale, weights), tasks, "Edit probes | " + probe["label"], pool=extra)
                data["effects"].append(dict(label=probe["label"], rows=enhanced.effects(extra, original_probe, rows)))

            def repeat(use, weights, label):
                return summary(render_group(state(use, weights), [(0, 9241, False), (1, 9241, False)],
                                            "Second seed | " + label, baseline=label == "Original"))

            pool = profile_search.finalists(trials, base, scale, limit + 2)
            picks, data["search_note"] = enhanced.rescreen(pool, base, scale, limit, repeat)
            if picks is not None:
                chosen = picks
    else:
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
    total = data["renders"] + (2 * len(validation) + audit_cost) * (1 + len(chosen))
    if runtime.active:
        total -= len(original) + (audit_cost if held_out is not None else 0)
    elif not read_controls():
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
        if extra:
            companion = enhanced.companion(job, data)
            data["blend_note"] = "No other complete, copy-free epoch available for blending."
            if companion:
                pending = Path(scratch) / "blend.pending"
                try:
                    rank = enhanced.blend(source, Path(companion["path"]), pending)
                except (ValueError, OSError) as exc:
                    data["blend_note"] = "Blend skipped. " + str(exc)[:200]
                else:
                    t = dict(id=len(trials)+1, blocks={}, scale=scale, metrics=None,
                             blend=[data["studio_epoch"], companion["epoch"]])
                    trials.append(t)
                    chosen.append(t)
                    candidates[t["id"]] = pending
                    total += len(original) + audit_cost
                    data["blend_note"] = (f'50/50 effective updates from E{t["blend"][0]} and E{t["blend"][1]} '
                                          f'· rank {rank} · Trial {t["id"]}. Subject to all export checks.')
        try:
            # Finish all unmodified comparisons on the original before swapping any weights.
            for t in sorted(chosen, key=lambda t: t["id"] in candidates):
                title = f"Trial {t['id']}"
                if t["id"] in candidates:
                    swap(t, candidates)
                thumbs[title] = []
                s = state(t["scale"], {})
                tasks = [(r["scene"], r["seed"], r["plain"]) for r in original]
                rows = render_group(s, tasks, f"Checking {title}", thumbs[title], baked=t.get("blend") or t["blocks"])
                t.update(rows=rows, tested=summary(rows), validation=compare(original, rows, scenes[:stop]))
                if t["blocks"] and t["scale"] != scale:
                    control = neutral[t["scale"]]
                    test_at_scale = compare(control["rows"], rows, scenes[:stop])
                    t.update(control=control["id"], at_scale=test_at_scale)
                    if not test_at_scale["passed"]:
                        t["validation"]["passed"] = False
                        t["validation"]["reasons"].append(f"No clear win over strength alone (trial {control['id']})")
        finally:
            if candidates and not engine.swap_primary_weights(str(source)):
                raise ValueError("Worker could not restore the original LoRA.")
        passing = [t for t in chosen if t["validation"]["passed"]]
        if runtime.active:
            final_checks(chosen, candidates, source, dest, passing)
            return data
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
    version = "4.1" if data.get("enhanced") else data["version"]
    parts = [f'<section class="card"><h2>Auto Profiler V{version} &middot; Prompt adherence</h2>',
             f'<p>{escape(data["source"])} &middot; {escape(data["model"])} &middot; {data["size"]} px '
             f'&middot; {data["renders"]} renders &middot; {escape(data["depth"])}</p>',
             f'<h3>{decision} &middot; Load at {data["use_at"]:.3f}</h3>',
             f'<p>References &middot; {escape(views)}. Trigger &middot; {escape(data["trigger"])}</p>']
    if data.get("reason"):
        parts.append(f'<p>{escape(data["reason"])}</p>')
    if data["version"] == 4:
        from .studio_check import report
        parts.append(report(data))
        if data.get("enhanced"):
            from .profile_enhanced import report as effects_report
            parts.append(effects_report(data))
    if data["version"] in (3, 4):
        from fizgig.krea2 import profile_final
        parts.append(profile_final.report_html(data))
    for item in data["exports"] if data["version"] == 2 else []:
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
            typ = "Blend" if t.get("blend") else "Blocks" if t["blocks"] else "Strength only"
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
    if data.get("screen") and data["probes"]:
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
        if any(p.get("regions") for p in data["probes"]):
            parts.append('<h3>Where the image changed</h3><p>Mean absolute change on the two search scenes '
                         'as a share of the pixel range. Face and below-face regions use the original face box. '
                         'The outer band includes the edges of the picture. Edge contrast is a signed change '
                         'inside the face box. Lighting and movement affect all of these. These measurements '
                         'cannot isolate skin, clothing or background by themselves.</p>'
                         '<div style="overflow:auto"><table><tr><th>Group</th><th>Whole frame</th>'
                         '<th>Face</th><th>Below face</th><th>Outer band</th><th>Edge contrast</th></tr>')
            entries = sorted(data["probes"], key=lambda p: -p.get("regions", {}).get("frame", 0.))
            for p in entries:
                parts.append(f'<tr><td>{escape(p["label"])}</td>')
                parts.extend(f'<td>{number(p.get("regions", {}).get(k))}</td>'
                             for k in ("frame", "face", "below", "outer", "edges"))
                parts.append("</tr>")
            parts.append("</table></div>")
        for t in data["trials"]:
            settings = ", ".join(f"{escape(b)} {w:.4f}" for b, w in t["blocks"].items()) or "Original sliders"
            if t.get("blend"):
                settings = "Equal checkpoint blend"
            m = t["metrics"] or {}
            plain = f' &middot; No trigger {number(m.get("bleed"))}' if data["screen"].get("bleed") is not None else ""
            parts.append(f'<details><summary>Trial {t["id"]} &middot; {t["scale"]:.3f} &middot; '
                         f'Prompt {number(m.get("prompt"))} &middot; Reference {number(m.get("similarity"))}'
                         f'{plain}</summary>{settings}</details>')
    parts.append("</details></section>")
    return "".join(parts)
