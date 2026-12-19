"""Independent audit after a frozen shortlist. No optimizing on the audit prompts."""
import base64
import gc
import io
from pathlib import Path
import tempfile


def champions(passing):
    """Among passing trials, pick at most one per objective before looking at any audit scene."""
    def identity(s):
        return s["similarity"], s["weakest"], s["prompt"], -s["bleed"]

    def creative(s):
        return s["prompt"], s["margin"] or 0., s["similarity"], -s["bleed"]

    def balanced(s):
        return (.35 * s["similarity"] + .1 * s["weakest"] + s["prompt"] +
                .5 * (s["margin"] or 0.) - .15 * s["bleed"], s["prompt"], s["similarity"])

    roles = {}
    for name, metric in (("Balanced", balanced), ("Identity Max", identity), ("Creative", creative)):
        winner = max(passing, key=lambda t: metric(t["tested"]), default=None)
        if winner:
            roles.setdefault(winner["id"], []).append(name)
    return roles


def _picture(thumb):
    from PIL import Image
    with Image.open(io.BytesIO(base64.b64decode(thumb))) as im:
        return im.convert("RGB")


def audit_vision(engine, job, audit, progress, judge=None):
    """Run only after the last render. Release the denoiser before loading the vision model."""
    if not job["auto"]["vision"]:
        return
    from fizgig.krea2.vision_judge import VisionJudge
    if judge is None:
        import torch
        engine.reset()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        judge = VisionJudge(job["plan"]["text_encoder_path"], reuse=bool(job["auto"].get("enhanced")))
    total = sum(len(t["rows"]) // 2 for t in audit["runs"])
    done = 0
    for run in audit["runs"]:
        votes = run["vision"] = []
        for i, r in enumerate(run["rows"]):
            if r["plain"]:
                continue
            image = _picture(audit["pictures"][run["label"]][i])
            scene = job["auto"]["scenes"][r["scene"]]
            votes.append(judge.check(image, scene))
            if scene.get("details"):
                details = r["details"] = {}
                for question in scene["details"]:
                    label = question["category"]
                    if label == "Color" and details.get("Object") != "match":
                        details[label] = "uncertain"
                    else:
                        details[label] = judge.check(image, question)
                run.setdefault("detail_votes", []).extend(details.values())
            done += 1
            progress(f"Vision check {done}/{total} | {run['label']}")


def decide(audit, roles, scenes, start):
    from fizgig.krea2.prompt_profile import compare
    from fizgig.krea2.vision_judge import review
    original = audit["runs"][0]
    by_id = {r["id"]: r for r in audit["runs"]}
    approved = {}
    for number, names in roles.items():
        trial = by_id[number]
        reasons = trial["reasons"] = []
        controls = [original]
        if -1 in by_id:
            controls.append(by_id[-1])
        if trial.get("control"):
            controls.append(by_id[trial["control"]])
        for base in controls:
            result = compare(base["rows"], trial["rows"], scenes, start=start, require_gain=False)
            prefix = "Lab control: " if base.get("id") == -1 else "Same-strength control: " if base is not original else ""
            reasons.extend(prefix + r for r in result["reasons"])
            if "vision" in base:
                reasons.extend(prefix + msg for msg in review(base["vision"], trial.get("vision", [])))
            if "detail_votes" in base:
                reasons.extend(prefix + "Scene details · " + msg for msg in
                               review(base["detail_votes"], trial.get("detail_votes", [])))
        if not reasons:
            approved[number] = names
    return approved


def publish(data, approved, chosen, candidates, source, dest):
    """A strength-only result remains a recommendation. Never duplicate the same trial for different roles."""
    if not approved:
        data["reason"] = "Keep the original. No candidate cleared both validation and the independent checks."
        return
    by_id = {t["id"]: t for t in chosen}
    winners = data["recommendations"] = []
    folder = None
    for number, names in approved.items():
        t = by_id[number]
        rec = dict(mix=number, roles=names, use_at=t["scale"], path=str(source), modified=bool(t["blocks"] or t.get("blend")))
        if rec["modified"]:
            if folder is None:
                folder = Path(tempfile.mkdtemp(prefix=source.stem[:72] + "-", dir=dest))
            tag = names[0].replace(" ", "_")
            target = folder / f"{source.stem[:92]}_{tag}.safetensors"
            candidates[number].rename(target)
            rec["path"] = str(target)
            data["exports"].append(rec)
        winners.append(rec)
    first = winners[0]
    data.update(winner=first["mix"], use_at=first["use_at"])
    if not first["modified"]:
        data["reason"] = "Use the original file at the recommended strength for " + " / ".join(first["roles"]) + "."


def report_html(data):
    from html import escape

    def number(value):
        return "&mdash;" if value is None else f"{value:.4f}"

    parts = []
    perf = data["telemetry"]
    parts.append(f'<p>{perf["generated"]} new images &middot; {perf["cache_hits"]} resumed &middot; '
                 f'{perf["resident_prompts"]} / {perf.get("prompts", "—")} prompts cached on GPU '
                 f'({perf.get("cache_mib", 0)} MiB) &middot; '
                 f'{perf.get("seconds", 0):.1f} s elapsed</p>')
    if perf.get("released"):
        parts.append(f'<p>VRAM headroom fell below 5 GiB. Released {perf["released"]} cached prompts. '
                     'The sampling settings stayed unchanged.</p>')
    if perf.get("median_render_ms"):
        parts.append(f'<p>Median render {perf["median_render_ms"]:.0f} ms &middot; '
                     f'Median scoring {perf["median_score_ms"]:.0f} ms. '
                     'CPU scoring overlaps with the next render.</p>')
    for item in data.get("recommendations", []):
        parts.append(f'<h3>{" / ".join(item["roles"])} &middot; Trial {item["mix"]} &middot; '
                     f'Load at {item["use_at"]:.3f}</h3>')
        parts.append("<p>Use neutral block sliders.</p>" if item["modified"] else "<p>Use the original file.</p>")
        parts.append(f'<code style="overflow-wrap:anywhere">{escape(item["path"])}</code>')
    audit = data.get("audit")
    if not audit:
        return "".join(parts)
    parts.append('<h3>Independent checks</h3><p>These scenes and seeds were kept out of selection. '
                 'An unsuccessful trial can appear here for comparison but cannot be upgraded to a winner.</p>')
    if data["vision"]:
        parts.append('<p>The local vision model answers twice with the descriptions reversed. '
                     'Only agreement counts. Review uncertain details in the pictures below.</p>')
    parts.append('<div style="overflow:auto"><table><tr><th>Frozen selection</th><th>Strength</th>'
                 '<th>Prompt</th><th>Reference</th><th>Weakest</th><th>No trigger</th><th>Detail matches</th>'
                 '<th>Decision</th></tr>')
    for t in audit["runs"]:
        roles = audit["roles"].get(t["id"])
        role = " / ".join(roles) if roles else "Control" if t["id"] else "Starting file"
        if t["id"] == data.get("diagnostic_trial"):
            role = "Rejected in validation"
        scores = t["metrics"] or {}
        votes = t.get("vision") or []
        coverage = f'{votes.count("match")} of {len(votes)}' if votes else "&mdash;"
        why = " / ".join(t.get("reasons", [])) or ("Passed" if "reasons" in t else "Comparison")
        parts.append(f'<tr><td>{t["label"]} &middot; {role}</td><td>{t["scale"]:.3f}</td>')
        parts.extend(f'<td>{number(scores.get(k))}</td>' for k in ("prompt", "similarity", "weakest", "bleed"))
        parts.append(f'<td>{coverage}</td><td>{escape(why)}</td></tr>')
    parts.append("</table></div>")
    for j, row in enumerate(audit["runs"][0]["rows"]):
        scene = data["scenes"][row["scene"]]
        trigger = "Without trigger" if row["plain"] else "With trigger"
        parts.append(f'<details{" open" if not j else ""}><summary>{escape(scene["category"])} &middot; '
                     f'{trigger} &middot; Seed {row["seed"]} &middot; {escape(scene["prompt"])}</summary>'
                     '<div style="display:flex;gap:10px;overflow:auto">')
        for t in audit["runs"]:
            photo = data["thumbs"]["Audit " + t["label"]][j]
            scores = t["rows"][j]
            votes = t.get("vision") or []
            result = votes[j // 2] if not row["plain"] and j // 2 < len(votes) else ""
            if scores.get("details"):
                result += " · " + " · ".join(f"{k} {v}" for k, v in scores["details"].items())
            if scores.get("copy"):
                result += " · Possible copy of " + scores["copy"]
            parts.append(f'<div><b>{t["label"]}</b><br><img loading="lazy" width="224" alt="Independent test" '
                         f'src="data:image/jpeg;base64,{photo}"><br>Prompt {number(scores["prompt"])}'
                         f'<br>Reference {number(scores["similarity"])}<br>{escape(result)}</div>')
        parts.append("</div></details>")
    return "".join(parts)
