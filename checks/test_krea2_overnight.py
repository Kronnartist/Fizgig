"""Offline checks for matched Krea 2 scoring, controls, resume and the overnight workflow."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fizgig.krea2 import intelligence as iq
from fizgig.krea2 import lab, vision_judge


def row(epoch, face, prompt, signature="suite", weak=None):
    per = [dict(face=face if weak is None else weak, clip=prompt),
           dict(face=face if weak is None else 2 * face - weak, clip=prompt)]
    return dict(epoch=epoch, signature=signature, modes={"turbo": dict(face=face, clip=prompt, per_prompt=per,
                                                                     balance=.5 * face + prompt)})


def test_shortlist_balances_identity_and_prompt_and_weakest():
    rows = [row(1, .48, .40), row(2, .64, .29), row(3, .633, .32), row(4, .615, .323)]
    picks = iq.health(rows)["shortlist"]
    assert [p["epoch"] for p in picks] == [3, 2, 4]
    rows.append(row(5, .633, .32, weak=.521))
    assert iq.health(rows)["recommended"] == 3
    point = iq.point(1, dict(face=.65, clip=.35, per_prompt=[dict(face=float("nan"), clip=.35)]))
    assert point is None
    assert iq.shortlist([]) == []
    assert not iq.health([row(1, .7, .4, "old"), row(2, .4, .3)])["declining"]


def test_health_resets_on_gaps_and_skips_false_stops():
    good = [row(i, .63, .34) for i in range(3, 7)]
    assert iq.health(good)["plateau"] and not iq.health(good)["declining"]
    worse = [row(i, .63, .31) for i in range(7, 10)]
    assert iq.health(good + worse)["declining"]
    assert not iq.health(good + [row(i, .68, .31) for i in range(7, 10)])["declining"]
    assert iq.health(good + [row(i, .68, .31) for i in range(7, 10)])["prompt_loss"]
    assert not iq.health(good + [dict(epoch=7, signature="suite")] + worse[1:])["declining"]
    assert not iq.health(good + [row(7, .7, .32, "different")] + worse[1:])["declining"]
    assert iq.health(good + [dict(epoch=7, signature="suite")])["status"] == "Missed check"


def test_smart_evaluation_and_post_training_calibration(tmp_path):
    tracker = lab.Lab(tmp_path, "sample", {"score", "smart", "pair", "calibrate"}, tmp_path, 0, {},
                      raw_every=0, trigger="zzq")
    seen = []
    def measure(images, prompts):
        assert prompts == ["a person on a boat"]
        face, prompt = map(float, str(images[0]).split("_"))
        return dict(face=face, clip=prompt, balance=.5 * face + prompt)
    def render(folder, mode, strengths, epoch):
        seen.append(epoch)
        return [".638_.30" if s > 1 else ".59_.312" for s in strengths]
    tracker.scorer = SimpleNamespace(names=["ref"], sources=["ref"], measure=measure)
    for epoch, values in enumerate([".45_.355", ".641_.285", ".634_.321", ".62_.324"], 1):
        (tmp_path / f"sample-{epoch:06d}.safetensors").touch()
        tracker.evaluate(epoch, [values], ["zzq, a person on a boat"], {"recipe": "fixed"}, True, render)
    assert not seen
    assert tracker.report["best"] == 3
    tracker.finish(SimpleNamespace(trainable_modules=lambda: [1], load_trainable=lambda path: 1))
    sweep = tracker.report["calibration"]
    assert sweep["status"] == "complete" and sweep["epochs"] == [3, 2, 4]
    assert tracker.report["calibrated"]["turbo"]["epoch"] == 3
    assert tracker.report["calibrated"]["turbo"]["strength"] == 1.
    assert iq.scoring_text("ZZQ, a face in zzqland", "zzq") == "a face in zzqland"


def test_repeat_diagnostic():
    refs = [np.zeros((3, 3))]
    assert "reference" in iq.repeated([np.zeros((3, 3))], refs)
    assert "previews" in iq.repeated([np.ones((3, 3))] * 2, refs)
    assert not iq.repeated([np.ones((3, 3))], refs)


def test_vision_requires_agreement():
    a, b = [.7, .1, .1], [.04, .8, .03]
    assert vision_judge.verdict(a, b) == "match"
    assert vision_judge.verdict(b, a) == "alternative"
    assert vision_judge.verdict(a, a) == "uncertain"
    assert vision_judge.review(["match"], ["uncertain"])
    assert vision_judge.review(["match", "uncertain"], ["match", "alternative"])
    assert not vision_judge.review(["match", "uncertain"], ["match", "match"])


def test_overnight_is_opt_in_and_never_enables_stopping(tmp_path):
    from PIL import Image
    from fizgig.families.registry import get
    from fizgig.families import form, launch
    family = get("krea2")
    models = {}
    for f in family.model_files:
        file = tmp_path / (f.pref_key + ".safetensors")
        file.touch()
        models[f.pref_key] = str(file)
    folder = tmp_path / "training"
    folder.mkdir()
    Image.new("RGB", (128, 128)).save(folder / "sample.png")
    (folder / "sample.txt").write_text("myactor, a photo of a person")
    v = {r["key"]: r.get("default") for s in form.form(family)["sections"] for r in s["rows"] if r}
    v.update(LORA_NAME="sample", LORA_OUTPUT_DIR=str(tmp_path), DATASET_CONFIG=str(tmp_path / "set.toml"),
             SAMPLE_PROMPT="myactor, a portrait", CAPTION_TRIGGER_WORD="myactor", METADATA_TRIGGER_PHRASE="myactor")
    preset = next(p for name, p in family.presets if "Identity 5090" in name)
    values = form.apply_preset(family, {**form.DEFAULTS, **v}, preset)

    def inputs(**kwargs):
        return form.inputs(family, dict(values, **kwargs), models=models, python="python", repo_dir=".",
                           image_folder=str(folder), cache_root=str(tmp_path / "cache"), samples_dir=str(tmp_path / "s"))

    assert not inputs().get("KREA2_OVERNIGHT")
    auto = inputs(KREA2_OVERNIGHT=True)
    assert auto["krea2_lab"] == ["profile", "score", "pair", "calibrate", "smart"]
    plan = launch.plan(family, auto)
    assert not plan.problems
    cmd = plan.stages[-1].cmd
    assert cmd[cmd.index("--krea2_lab") + 1] == "profile,score,pair,calibrate,smart"
    bad = launch.plan(family, inputs(KREA2_OVERNIGHT=True, METADATA_TRIGGER_PHRASE="", CAPTION_TRIGGER_WORD=""))
    assert any("distinct trigger" in msg for msg in bad.problems)
    assert "calibrate" not in inputs(KREA2_SMART=True)["krea2_lab"]


def test_cancel_overnight_queue_clears_waiting_jobs(monkeypatch):
    import threading
    from fizgig.web import tools
    monkeypatch.setattr(tools, "_J", {"profile": tools._job()})
    monkeypatch.setattr(tools, "_overnight", [])
    first = threading.Event()
    def waiting(ticket):
        first.set()
        return "Training"
    tools.queue_profile("first", waiting, enqueue=True)
    assert first.wait(2)
    tools.queue_profile("second", waiting, enqueue=True)
    assert tools.status("profile")["queued"] == ["second"]
    assert tools.stop("profile")
    assert "queued" not in tools.status("profile")


def test_three_distinct_winners_and_strength_recommendation(tmp_path):
    from fizgig.krea2.profile_final import champions, publish
    def trial(index, face, prompt, bleed, blocks):
        return dict(id=index, blocks=blocks, scale=1.1,
                    tested=dict(similarity=face, prompt=prompt, bleed=bleed, weakest=face, margin=.005))
    chosen = [trial(1, .654, .32, .35, {"a": 1.1}), trial(2, .650, .334, .39, {"b": 1.1}),
              trial(3, .646, .335, .43, {})]
    chosen[1]["tested"]["bleed"] = .30
    roles = champions(chosen)
    assert roles == {2: ["Balanced"], 1: ["Identity Max"], 3: ["Creative"]}
    copies = {i: tmp_path / f"{i}.pending" for i in (1, 2)}
    for path in copies.values():
        path.write_bytes(b"checked")
    source = tmp_path / "source.safetensors"
    source.write_bytes(b"source")
    data = dict(exports=[])
    publish(data, roles, chosen, copies, source, tmp_path)
    assert data["winner"] == 2 and len(data["exports"]) == 2
    assert data["recommendations"][-1]["path"] == str(source)
    assert all(Path(e["path"]).read_bytes() == b"checked" for e in data["exports"])
    assert source.read_bytes() == b"source"


def test_probe_regions_measure_only_observed_pixels():
    from PIL import Image
    from fizgig.families.block_profile import _thumb
    from fizgig.krea2.profile_search import regions
    a = _thumb(Image.new("RGB", (128, 128), "white"))
    b = _thumb(Image.new("RGB", (128, 128), "black"))
    result = regions([a], [b], [[.25, .25, .75, .75]])
    assert result["face"] == result["below"] == result["outer"] == 1.
    assert result["edges"] == 0.
    assert "face" not in regions([a, a], [b, a], [None, [.1, .2, .3, .4]])


def test_challenge_distinct_from_independent_audit():
    from fizgig.web import auto_profile
    for kind, lines in auto_profile.CHALLENGES.items():
        job = dict(auto=dict(trigger="trigger001"))
        opts = dict(kind=kind, subject="pilot", version=3, two_way=True, depth="ultimate", prompts="\n".join(lines))
        spec = auto_profile.configure(job, opts)["auto"]
        assert len(lines) == 10
        assert spec["audit_start"] == 18
        assert len(spec["scenes"]) == len({s["prompt"] for s in spec["scenes"]}) == 26
        assert all("trigger001" not in s["prompt"] for s in spec["scenes"])


def test_clip_sections_protect_late_instructions():
    tokenizer = SimpleNamespace(encode=lambda t: t.split())
    prompt = " ".join(["book"] * 70 + ["in", "a", "library,", "holding", "a", "red", "umbrella"])
    sections = iq.clip_sections(prompt, tokenizer)
    assert " ".join(sections) == prompt and len(sections) == 2
    assert min(map(lambda p: len(p.split()), sections)) > 20
    assert all(len(part.split()) <= 75 for part in sections)
    assert iq.clip_sections("an orange coat", tokenizer) == ["an orange coat"]


def test_calibration_requires_both_scores_at_matched_strength():
    p = dict(strength=1., epoch=1, face=.6, clip=.34)
    over = dict(p, strength=1.25, face=.68, clip=.339)
    weak = dict(p, strength=.9, face=.599, clip=.36)
    good = dict(p, strength=1.1, face=.615, clip=.342)
    assert "prompt" in iq.strength_check(p, over)
    assert "identity" in iq.strength_check(p, weak)
    assert iq.calibrated([over, weak]) is None
    assert iq.calibrated([p, over, weak, good]) == good
    assert iq.calibrated([p, over, weak]) == p
    original = dict(p, per_prompt=[dict(face=.6, clip=.34)] * 2)
    trial = dict(good, per_prompt=[dict(face=.66, clip=.36), dict(face=.57, clip=.324)])
    assert iq.calibrated([original, trial]) == original


def test_ultimate_rejects_unwanted_likeness_as_a_search_shortcut():
    from fizgig.krea2.profile_search import utility
    base = dict(prompt=.35, similarity=.61, weakest=.59, margin=.05, bleed=.44)
    better = dict(base, similarity=.62)
    assert utility(better, base) > utility(base, base)
    assert utility(dict(better, bleed=.47), base) < utility(base, base)
    assert utility(dict(base, bleed=.32), base) == utility(base, base)


def test_missing_recipe_cannot_leave_a_stale_pick(tmp_path):
    tracker = lab.Lab(tmp_path, "data", {"score", "smart"}, tmp_path, 0, {}, raw_every=0, trigger="zzq")
    tracker.report.update(modes={"turbo": {"best": 3}}, health={"turbo": {"recommended": 3}},
                          calibrated={"turbo": {"epoch": 3}}, checks=[{"epoch": 4}])
    tracker._rank()
    assert not tracker.report["modes"] and not tracker.report["health"] and not tracker.report["calibrated"]


def test_timer_averages_bursts_and_ignores_resumed_frames(monkeypatch):
    from fizgig.scripts import profile_run
    ticks = iter([0., .1, 5., 5.1, 10., 10.1, 15., 15.01, 30.])
    monkeypatch.setattr(profile_run, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    timer = profile_run._RenderTimer()
    for i in range(1, 7):
        assert "about" not in timer.message(i, 31, "Testing")
    assert "about 1m 0s" in timer.message(7, 31, "Testing")
    assert "about" not in timer.message(8, 31, "Resumed | Testing")
    assert "about" not in timer.message(9, 31, "Testing")
    assert "about" not in timer.message(21, 31, "Testing")
    assert "about" not in timer.message(31, 31, "Vision check")
