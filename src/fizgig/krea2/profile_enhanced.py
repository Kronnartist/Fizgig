"""Optional V4.1 diagnostics and same-run checkpoint mixtures. No test-set tuning."""
from html import escape
import math
from statistics import mean


PROBES = [
    ("Expression", "close portrait of a {subject} by a stone wall, ", "big smile", "frown"),
    ("Clothing", "waist-up photo of a {subject} at a harbor, ", "red sweater", "green sweater"),
    ("Pose", "portrait of a {subject} beside a bookshelf, ", "side profile", "facing the camera"),
    ("Light", "portrait of a {subject} on a terrace in ", "soft daylight", "orange sunset light"),
    ("Accessory", "portrait of a {subject} in a cafe, ", "wearing sunglasses", "wearing clear glasses"),
    ("Setting", "portrait of a {subject} in a black jacket, ", "in a forest", "in a kitchen"),
]


def plan(probes, base):
    """Probe one helpful and one harmful direction, using search images only."""
    from .profile_search import utility
    ordered = sorted([p for p in probes if p["metrics"]], key=lambda p: utility(p["metrics"], base))
    return ordered[:1] + (ordered[-1:] if len(ordered) > 1 else [])


def effects(scenes, base, rows):
    """Report paired changes for each attribute. Hide partial pairs, even if one side is valid."""
    if len(base) != len(rows) or len(rows) != len(scenes) or len(rows) % 2:
        raise ValueError("Unmatched diagnostic probes")
    result = []
    for i in range(0, len(rows), 2):
        a, b = base[i:i+2], rows[i:i+2]
        part = dict(category=scenes[i]["category"])
        if all(r["valid"] for r in a+b) and all(
                x["scene"] == y["scene"] == i+j and x["seed"] == y["seed"] for j, (x, y) in enumerate(zip(a, b))):
            for key in ("similarity", "prompt", "margin"):
                part[key] = mean(y[key] - x[key] for x, y in zip(a, b))
            part["worst"] = min(y["similarity"] - x["similarity"] for x, y in zip(a, b))
        result.append(part)
    return result


def rescreen(trials, base, scale, limit, render):
    """Spend one extra search seed only on the shortlist and runners-up. Never use validation images."""
    from .profile_search import finalists, utility
    original = render(scale, {}, "Original")
    if not original:
        return None, "Extra search seed unscorable. Retained the initial shortlist."
    measured = []
    for t in trials:
        other = t["repeat"] = render(t["scale"], t["blocks"], f"Trial {t['id']}")
        if other:
            # Rank by average evidence with additional weight on the less stable seed.
            worst = min(((t["metrics"], base), (other, original)), key=lambda p: utility(*p))
            metrics = {}
            for key, value in base.items():
                if key == "bleed" or value is None:
                    metrics[key] = t["metrics"][key]
                else:
                    delta = ((t["metrics"][key]-value) + (other[key]-original[key])) / 2
                    metrics[key] = value + .7*delta + .3*(worst[0][key]-worst[1][key])
            measured.append(dict(t, metrics=metrics))
    selected = finalists(measured, base, scale, limit)
    chosen = [next(t for t in trials if t["id"] == pick["id"]) for pick in selected]
    return chosen, f"Second seed · {len(measured)} of {len(trials)} candidates scorable."


def companion(job, data):
    """Consider a complete, copy-free alternate epoch. It still needs both evaluation stages."""
    from .profile_search import utility
    current = next(r for r in data["studio"] if r["epoch"] == data["studio_epoch"])
    others = [r for r in data["studio"] if r["epoch"] and r is not current and r["metrics"]
              and not any(s.get("copy") for s in r["rows"])]
    if not others:
        return None
    best = max(others, key=lambda r: utility(r["metrics"], current["metrics"]))
    return next(c for c in job["checkpoints"] if c["epoch"] == best["epoch"])


def blend(source, other, dest):
    """Compose 0.5*delta1 + 0.5*delta2 by concatenating factors. No cross terms or SVD."""
    import torch
    from safetensors import safe_open, SafetensorError
    from safetensors.torch import save_file
    if dest.exists() or source.resolve() == other.resolve():
        raise ValueError("Expected two different checkpoints and a fresh output path.")
    out = {}
    down, up, alpha = ".lora_down.weight", ".lora_up.weight", ".alpha"
    try:
        with safe_open(source, framework="pt") as a, safe_open(other, framework="pt") as b:
            m, n = a.metadata() or {}, b.metadata() or {}
            if (m.get("ss_network_module") != "fizgig.families (krea2, lora)" or
                    any(not m.get(k) or m[k] != n.get(k) for k in
                        ("ss_network_module", "ss_training_started_at", "ss_sd_model_name", "ss_network_dim"))):
                raise ValueError("Missing or different Krea 2 run metadata.")
            for key in ("ss_trigger_word", "modelspec.trigger_phrase", "ss_base_model_version",
                        "modelspec.architecture"):
                if m.get(key) != n.get(key):
                    raise ValueError("Checkpoint triggers or model families differ.")
            names = sorted(k[:-len(down)] for k in a.keys() if k.endswith(down))
            if not names or set(a.keys()) != set(b.keys()) or set(a.keys()) != {
                    name+s for name in names for s in (down, up, alpha)}:
                raise ValueError("Only matching linear LoRAs with explicit alpha are supported.")
            rank = int(m["ss_network_dim"])
            if not (1 <= rank <= 128):
                raise ValueError("Blend would exceed rank 256.")
            for name in names:
                factors = []
                for f in (a, b):
                    x, y, c = (f.get_tensor(name+s) for s in (down, up, alpha))
                    if (x.ndim != 2 or y.ndim != 2 or x.shape[0] != rank or y.shape[1] != rank or
                            x.dtype != y.dtype or x.dtype not in (torch.float16, torch.bfloat16, torch.float32) or
                            c.numel() != 1 or not math.isfinite(c.item()) or c.item() <= 0):
                        raise ValueError("Unsupported rank, type or alpha.")
                    # One half of each delta is applied via the output alpha / output rank.
                    y = (y.float() * (c.item()/rank)).to(y.dtype)
                    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                        raise ValueError("Non-finite weights.")
                    factors.append((x, y))
                if any(x.shape != y.shape or x.dtype != y.dtype for x, y in zip(*factors)):
                    raise ValueError("Mismatched factor layout.")
                out[name+down] = torch.cat([p[0] for p in factors], dim=0)
                out[name+up] = torch.cat([p[1] for p in factors], dim=1)
                out[name+alpha] = torch.tensor(float(rank))
        meta = {k: m[k] for k in ("ss_network_module", "ss_sd_model_name", "modelspec.architecture",
                                   "modelspec.usage_hint", "ss_base_model_version", "ss_trigger_word",
                                   "modelspec.trigger_phrase", "modelspec.implementation") if k in m}
        meta.update(ss_network_dim=str(2*rank), ss_network_alpha=str(rank), fizgig_mix="equal effective deltas")
        save_file(out, str(dest), metadata=meta)
    except SafetensorError as exc:
        raise ValueError("Cannot read or store compatible adapter weights.") from exc
    return rank*2


def report(data):
    if not data.get("enhanced"):
        return ""
    out = ["<h3>V4.1 · Repeatability and local block effects</h3>"]
    for key in ("search_note", "blend_note"):
        if data.get(key):
            out.append(f'<p>{escape(data[key])}</p>')
    if data.get("effects"):
        out.append('<p>Lowering each group changes these scores relative to the original on two matched directions. '
                   'Positive is better. Blank cells mean incomplete evidence. Effects depend on this model, '
                   'seed and scene. Validation and independent checks use separate prompts.</p>'
                   '<div style="overflow:auto"><table><tr><th>Group</th><th>Edit</th><th>Identity</th>'
                   '<th>Worst ID change</th><th>Prompt fit</th><th>Margin</th></tr>')
        for group in data["effects"]:
            for r in group["rows"]:
                cells = "".join(f'<td>{r[k]:+.4f}</td>' if k in r else '<td>—</td>'
                                for k in ("similarity", "worst", "prompt", "margin"))
                out.append(f'<tr><td>{escape(group["label"])}</td><td>{escape(r["category"])}</td>{cells}</tr>')
        out.append('</table></div>')
    return "".join(out)
