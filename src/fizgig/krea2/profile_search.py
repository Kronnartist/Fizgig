"""Diversified, deterministic Krea 2 block search. No final or independent images enter this module."""
import math

MODES = ("Balanced", "Creative", "Identity Max", "Detail")


def utility(scores, base, mode="Balanced"):
    """Scale changes by practical score tolerances. Protect both sides even in specialist searches."""
    p = (scores["prompt"] - base["prompt"]) / .005
    a = ((scores.get("margin") or 0.) - (base.get("margin") or 0.)) / .008
    f = (scores["similarity"] - base["similarity"]) / .02
    w = (scores["weakest"] - base["weakest"]) / .035
    protect = 1.4 * min(0., p, f) + .65 * min(0., a, w)
    if scores.get("bleed") is not None and base.get("bleed") is not None:
        # Prioritize directions that hold likeness without leaking the subject into untriggered scenes.
        # No bonus for lowering resemblance alone, since a different composition can do that too.
        protect -= .75 * max(0., (scores["bleed"] - base["bleed"]) / .01)
    weights = {"Balanced": (1., .65, .8, .4), "Creative": (1.7, 1., .4, .25),
               "Identity Max": (.65, .35, 1.45, .8), "Detail": (.75, 1.5, .6, .5)}
    return protect + sum(c * math.tanh(x) for c, x in zip(weights[mode], (p, a, f, w)))


def directions(probes, trials, base, norms, scale, index, count):
    """Probe reductions estimate local derivatives. Try both signs, varied widths and objectives."""
    from fizgig.krea2.prompt_profile import normalize
    usable = [p for p in probes if p["metrics"]]
    if len(usable) < 2:
        return
    measured = [t for t in trials if t["metrics"]]
    seen = {(t["scale"], tuple(sorted(t["blocks"].items()))) for t in trials}
    step = .105 / (1 + .45 * index)
    for n in range(count * 6):
        mode = MODES[n % len(MODES)]
        group = n // len(MODES)
        def rank(t):
            return utility(t["metrics"], base, mode)
        ordered = sorted(usable, key=rank, reverse=True)
        width = min(len(ordered) // 2, (1, 3, 2, 5)[(group + index) % 4])
        offset = ((index + group // 2) * width) % max(1, len(ordered) // 3)
        up = ordered[::-1][offset:offset+width]
        down = ordered[offset:offset+width]
        parents = sorted((t for t in measured if t["blocks"]), key=rank, reverse=True)
        parent = parents[(group // 2) % min(3, len(parents))] if index and parents and group % 3 != 2 else None
        use = parent["scale"] if parent else scale
        if group % 3 == 1:
            controls = [t for t in measured if not t["blocks"]]
            if controls:
                use = max(controls, key=rank)["scale"]
        weights = dict(parent["blocks"]) if parent else {}
        for direction, blocks in ((-1, down), (1, up)):
            if group % 4 == (2 if direction == 1 else 3):
                continue
            for p in blocks:
                for bid in p["ids"]:
                    weights[bid] = min(1.4, max(.65, weights.get(bid, 1.) + direction * step))
        weights = normalize(weights, norms)
        key = use, tuple(sorted(weights.items()))
        if weights and key not in seen:
            yield use, weights
            seen.add(key)
            count -= 1
            if not count:
                return


def finalists(trials, base, scale, limit):
    """Freeze a balanced candidate and different specialists, with unmodified strength controls."""
    measured = [t for t in trials if t["metrics"]]
    neutral = {t["scale"]: t for t in measured if not t["blocks"]}
    if not measured:
        return []
    chosen = []
    if neutral:
        chosen.append(max(neutral.values(), key=lambda t: utility(t["metrics"], base)))
    for mode in MODES:
        pool = [t for t in measured if t["blocks"] and t not in chosen and
                (t["scale"] == scale or t["scale"] in neutral)]
        if len(chosen) >= limit or not pool:
            break
        def rank(t):
            value = utility(t["metrics"], base, mode)
            if t["scale"] != scale:
                value += .45 * utility(t["metrics"], neutral[t["scale"]]["metrics"], mode)
            # Prefer independent directions over almost identical mixes when scores are close.
            distances = [sum((t["blocks"].get(k, 1) - p["blocks"].get(k, 1))**2
                             for k in t["blocks"].keys() | p["blocks"].keys())
                         for p in chosen if p["blocks"]]
            return value + min(.2, .8 * math.sqrt(min(distances))) if distances else value
        winner = max(pool, key=rank)
        winner["search_role"] = mode
        chosen.append(winner)
    for t in chosen.copy():
        if t["scale"] != scale and neutral[t["scale"]] not in chosen:
            chosen.append(neutral[t["scale"]])
    return chosen


def regions(originals, probes, boxes):
    """Paired image diagnostics on matched thumbnails. Pixel changes are not segmentation or quality."""
    from fizgig.krea2.profile_final import _picture
    import numpy as np
    from statistics import mean

    values = []
    for orig, current, box in zip(originals, probes, boxes):
        a, b = (np.asarray(_picture(img), dtype=np.float32) / 255. for img in (orig, current))
        if a.shape != b.shape:
            continue
        delta = np.abs(b - a).mean(axis=2)
        h, w = delta.shape
        border = np.ones((h, w), dtype=bool)
        border[h//6:-h//6, w//6:-w//6] = False
        result = {"frame": float(delta.mean()), "outer": float(delta[border].mean())}
        if box:
            x1, y1, x2, y2 = (max(0, min(int(round(z * span)), span))
                              for z, span in zip(box, (w, h, w, h)))
            width, height = x2 - x1, y2 - y1
            if min(width, height) >= 8:
                result["face"] = float(delta[y1:y2, x1:x2].mean())
                torso = delta[y2:y2+height, max(0, x1-width//2):x2+width//2]
                if torso.shape[0] >= 8:
                    result["below"] = float(torso.mean())
                # Change in local contrast on the original face rectangle. Pose and light can move it too.
                def edges(pixels):
                    crop = pixels[y1:y2, x1:x2].mean(axis=2)
                    return np.abs(np.diff(crop, axis=0)).mean() + np.abs(np.diff(crop, axis=1)).mean()
                result["edges"] = float(edges(b) - edges(a))
        values.append(result)
    return {k: mean(v[k] for v in values) for k in ("frame", "outer", "face", "below", "edges")
            if values and all(k in v for v in values)}
