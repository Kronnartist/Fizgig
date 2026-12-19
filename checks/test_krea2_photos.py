"""Krea 2 Lab photo tools. Synthetic features keep these independent of the model cache and GPU."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from fizgig.families import form, launch
from fizgig.families.registry import get
from fizgig.krea2 import curation, lab
from fizgig.web.krea2_lab import export_subset


def monitor(tmp_path, monkeypatch, flags, start=0, raw_every=None):
    monkeypatch.setattr(lab, "comparison", lambda *args: None)
    tracker = lab.Lab(tmp_path, "run", flags, tmp_path, start, {}, raw_every=raw_every)

    def measure(images, prompts):
        assert len(images) == len(prompts)
        assert [p[0] for p in images] == prompts
        score = images[0][1]
        if score is None:
            raise ValueError("No face")
        return dict(face=score, clip=.3, balance=.5 * score + .3)

    tracker.scorer = SimpleNamespace(names=["ref"], sources=["one"], measure=measure)
    return tracker


def evaluate(tracker, epoch, raw, turbo, recipe=42, renders=None, optimum=1.2):
    prompts = ["portrait", "outdoors"]

    def render(directory, mode="raw", strengths=(), saved_epoch=None):
        if renders is not None:
            renders.append((saved_epoch or epoch, mode, strengths))
        if not strengths:
            return [(p, raw) for p in prompts]
        assert saved_epoch is not None
        target = .65 if mode == "raw" else optimum
        return [Frame(p, .9 - abs(s - target)) for p in prompts for s in strengths]

    class Frame(tuple):
        def __new__(cls, prompt, score):
            return super().__new__(cls, (prompt, score))

        def __fspath__(self):
            return self[0] + ".png"

    tracker.evaluate(epoch, [(p, turbo) for p in prompts], prompts, {"seed": recipe}, True, render)
    return tracker.report["checks"][-1]


def fake_net(tmp_path, epochs):
    loaded = []

    def load(path):
        loaded.append(Path(path).name)
        return 2

    for epoch in epochs:
        (tmp_path / f"run-{epoch:06d}.safetensors").touch()
    return SimpleNamespace(trainable_modules=lambda: [1, 2], load_trainable=load, loaded=loaded)


def test_dual_modes_wait_for_finish_and_rebuild_on_resume(tmp_path, monkeypatch):
    flags = {"score", "pair", "calibrate"}
    run = monitor(tmp_path, monkeypatch, flags)
    net = fake_net(tmp_path, range(1, 6))
    evaluate(run, 1, .75, .4)
    evaluate(run, 2, .6, .3)
    evaluate(run, 3, .4, .7)
    assert all("grid" not in row for row in run.report["checks"])
    assert run.report["calibration"]["status"] == "pending"
    run = monitor(tmp_path, monkeypatch, flags, start=3)
    assert run.report["divergent"]
    assert run.report["modes"]["raw"]["best"] == 1 and run.report["modes"]["turbo"]["best"] == 3
    evaluate(run, 4, .6, .6)
    evaluate(run, 5, None, .98)
    assert not run.report["calibrated"]
    run.finish(net)
    assert run.report["calibration"]["epochs"] == [4, 1, 3]
    assert net.loaded == [f"run-{i:06d}.safetensors" for i in (4, 1, 3)]
    assert run.report["calibration"]["status"] == "complete"
    first = run.report["checks"][0]
    assert [p["strength"] for p in first["grid"]["raw"]] == [.5, .65, .8, .9, 1., 1.2]
    assert run.report["calibrated"]["raw"]["strength"] == .65
    assert run.report["calibrated"]["turbo"]["strength"] == 1.2
    assert "grid" not in run.report["checks"][1]
    assert "grid" not in run.report["checks"][4]
    # Resuming a completed run should reuse complete matching results for selected checkpoints.
    run = monitor(tmp_path, monkeypatch, flags, start=5)
    evaluate(run, 6, .1, .1)
    run.finish(net)
    assert len(net.loaded) == 3
    assert run.report["calibration"]["completed"] == [4, 1, 3]


def test_shortlist_requires_matching_recipe_and_available_weights(tmp_path, monkeypatch):
    run = monitor(tmp_path, monkeypatch, {"score", "pair", "calibrate"})
    net = fake_net(tmp_path, [1, 3])
    evaluate(run, 1, .95, .95)
    evaluate(run, 2, .8, .8, recipe=99)
    evaluate(run, 3, .2, .2, recipe=99)
    run.finish(net)
    assert net.loaded == ["run-000003.safetensors"]
    assert run.report["calibrated"]["turbo"]["epoch"] == 3


def test_shortlist_identity_over_prompt_and_partial_load_rejected(tmp_path, monkeypatch):
    run = monitor(tmp_path, monkeypatch, {"score", "pair", "calibrate"})
    net = fake_net(tmp_path, [1, 2, 3, 4])
    for epoch in range(1, 5):
        row = evaluate(run, epoch, .5 if epoch < 4 else .2, .5 if epoch < 4 else .2)
        for m in row["modes"].values():
            m.update(clip=epoch * .2, balance=epoch * .2 + m["face"] * .5)
    net.load_trainable = lambda path: 1 if "000002." in path else 2
    run.finish(net)
    assert run.report["calibration"]["epochs"] == [3, 2, 1]
    assert run.report["calibration"]["completed"] == [3, 1]
    assert run.report["calibration"]["status"] == "partial"
    assert "grid" not in run.report["checks"][1]
    assert run.report["calibrated"]["raw"]["strength"] == .65


def test_no_paired_candidates_and_disabled_option(tmp_path, monkeypatch):
    net = fake_net(tmp_path, [1])
    for flags in ({"score", "pair"}, {"score", "pair", "calibrate"}):
        run = monitor(tmp_path, monkeypatch, flags)
        evaluate(run, 1, None, .6)
        run.finish(net)
        assert not net.loaded
        if "calibrate" in flags:
            assert run.report["calibration"]["status"] == "skipped"
        else:
            assert "calibration" not in run.report


def test_partial_failure_keeps_other_mode_and_never_stops(tmp_path, monkeypatch):
    run = monitor(tmp_path, monkeypatch, {"score", "pair", "stop"})
    evaluate(run, 3, .45, .65)
    for epoch in range(4, 7):
        evaluate(run, epoch, .55, .45)
    assert run.report["modes"]["turbo"]["declining"] and not run.stop
    row = evaluate(run, 7, None, .7)
    assert row["raw_error"] == "No face" and row["modes"]["turbo"]["face"] == .7
    row = evaluate(run, 8, .8, None)
    assert row["score_error"] == "No face" and run.report["modes"]["raw"]["best"] == 8
    assert not run.stop
    for epoch in range(9, 12):
        evaluate(run, epoch, .35, .3)
    assert run.stop


def test_turbo_cadence_over_sparse_saves_and_resume(tmp_path, monkeypatch):
    flags = {"pair", "score"}
    renders = []
    run = monitor(tmp_path, monkeypatch, flags, raw_every=3)
    for epoch in (4, 8):
        evaluate(run, epoch, .5, .7, renders=renders)
    run = monitor(tmp_path, monkeypatch, flags, start=8, raw_every=3)
    for epoch in (12, 16, 20, 24):
        evaluate(run, epoch, .5, .7, renders=renders)
    assert renders == [(12, "raw", ()), (24, "raw", ())]
    assert all("turbo" in r["modes"] for r in run.report["checks"])
    row = evaluate(run, 28, .4, .7, recipe=123, renders=renders)
    assert row["check"] == 1 and not row["raw_due"] and "raw" not in run.report["modes"]


@pytest.mark.parametrize("interval", [0, 1, 3])
def test_turbo_shortlist_and_refine_only_the_winner(tmp_path, monkeypatch, interval):
    flags = {"pair", "calibrate", "score"}
    run = monitor(tmp_path, monkeypatch, flags, raw_every=interval)
    net = fake_net(tmp_path, [1, 2, 3, 4, 5])
    renders = []
    for i, (raw, turbo) in enumerate(((.99, .1), (.2, .6), (None, .98), (.3, .7)), 1):
        evaluate(run, i, raw, turbo, renders=renders)
    assert len(renders) == (4 // interval if interval else 0)
    assert all(mode == "raw" and not strengths for _, mode, strengths in renders)
    renders.clear()
    run.finish(net)
    state = run.report["calibration"]
    assert state["status"] == "complete" and state["completed"] == [3, 4, 2]
    assert renders == [(i, "turbo", (.65, .9, 1.2)) for i in (3, 4, 2)] + [(3, "turbo", (.95, 1.1))]
    assert set(run.report["calibrated"]) == {"turbo"}
    assert run.report["calibrated"]["turbo"]["strength"] == 1.
    renders.clear()
    net.loaded.clear()
    run = monitor(tmp_path, monkeypatch, flags, start=4, raw_every=interval)
    evaluate(run, 5, .4, .2, renders=renders)
    renders.clear()
    run.finish(net)
    assert not renders and not net.loaded
    assert run.report["calibration"]["status"] == "complete"


@pytest.mark.parametrize("optimum,refine", [(.5, (.5, .8)), (.95, (.8, .95)), (1.2, (1.1,))])
def test_turbo_refinement_boundaries(tmp_path, monkeypatch, optimum, refine):
    run = monitor(tmp_path, monkeypatch, {"score", "pair", "calibrate"}, raw_every=0)
    net = fake_net(tmp_path, [1])
    renders = []
    evaluate(run, 1, .1, .3, renders=renders, optimum=optimum)
    run.finish(net)
    assert renders[-1] == (1, "turbo", refine)
    assert run.report["calibrated"]["turbo"]["strength"] == optimum


def test_switch_sweep_keeps_cache_and_filters_old_results(tmp_path, monkeypatch):
    flags = {"score", "pair", "calibrate"}
    net = fake_net(tmp_path, [1, 2, 3])
    run = monitor(tmp_path, monkeypatch, flags)
    evaluate(run, 1, .95, .96)
    run.finish(net)
    run = monitor(tmp_path, monkeypatch, flags, start=1, raw_every=0)
    renders = []
    evaluate(run, 2, .4, .4, renders=renders)
    run.finish(net)
    assert renders == [(2, "turbo", (.65, .9, 1.2)), (1, "turbo", (.95, 1.1))]
    assert set(run.report["calibrated"]) == {"turbo"}
    run = monitor(tmp_path, monkeypatch, flags, start=2)
    evaluate(run, 3, .1, .3)
    run.finish(net)
    assert set(run.report["calibrated"]) == {"turbo", "raw"}
    assert run.report["calibration"]["epochs"] == [1, 3]


def test_live_turbo_override_never_substitutes_raw_for_turbo(tmp_path, monkeypatch):
    run = monitor(tmp_path, monkeypatch, {"score", "pair", "calibrate"}, raw_every=3)
    evaluate(run, 1, .1, .4)
    run.evaluate(2, [("portrait", .9)], ["portrait"], {"turbo": 0}, False, None)
    row = run.report["checks"][-1]
    assert "Turbo is off" in row["pair_error"] and not row["modes"]
    net = fake_net(tmp_path, [1, 2])
    run.finish(net)
    assert not net.loaded and run.report["calibration"]["status"] == "skipped"


def test_turbo_stop_uses_only_consecutive_valid_turbo_checks(tmp_path, monkeypatch):
    run = monitor(tmp_path, monkeypatch, {"score", "pair", "stop"}, raw_every=3)
    evaluate(run, 3, .1, .8)
    for epoch in range(4, 7):
        evaluate(run, epoch, .9, None if epoch == 5 else .55)
    assert not run.stop
    evaluate(run, 7, .95, .5)
    assert not run.stop
    evaluate(run, 8, .99, .4)
    assert run.stop


def test_review_prefers_diversity_and_excludes_unreliable_faces():
    a, b, c, d, e = np.eye(5)

    def row(name, image, face=a, tags=("close", "front", "smiling", "portrait"), count=1):
        return dict(name=name, face=face, image=image, count=count, flags=[], detail=1., tags=tags,
                    tiny=np.zeros(2), clothes=image, background=image)
    rows = [row("one", a), row("same", a), row("two", b), row("three", c, tags=("medium", "left", "serious", "sitting")),
            row("other", d, face=b), row("group", e, count=2)]
    rows[2].update(clothes=a, background=a)
    assert curation.rank(rows, ["one"]) == ["one"]
    assert [r.get("rank") for r in rows] == [1, None, 3, 2, None, None]
    assert "Check identity" in rows[4]["flags"]
    assert "Similar to one" in rows[1]["flags"]
    assert "Similar clothes to one" in rows[2]["flags"] and "Similar background to one" in rows[2]["flags"]


def test_subset_is_independent_and_includes_only_its_own_sidecars(tmp_path):
    folder, dest = tmp_path / "photos", tmp_path / "exports"
    folder.mkdir()
    for name in ("one.png", "one-masklabel.png", "two.png"):
        Image.new("RGB", (64, 64)).save(folder / name)
    (folder / "one.txt").write_text("test")
    original = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert [p.name for p in lab.pictures(folder)] == ["one.png", "two.png"]
    result = export_subset(folder, ["one.png"], ".txt", dest)
    assert result["count"] == 1 and result["sidecars"] == 2
    copy = Path(result["folder"])
    assert {p.name for p in copy.iterdir()} == {"one.png", "one.txt", "one-masklabel.png"}
    (copy / "one.txt").write_text("changed")
    (copy / "one.png").write_bytes(b"changed")
    assert original == {p.name: p.read_bytes() for p in folder.iterdir()}
    for names in (["../one.png"], [], ["one-masklabel.png"], ["one.png", "one.png"]):
        with pytest.raises(ValueError):
            export_subset(folder, names, ".txt", dest)
    with pytest.raises(ValueError):
        export_subset(folder, ["one.png"], ".exe", dest)
    assert len(list(dest.iterdir())) == 1


@pytest.mark.parametrize("label", ["Attention Identity", "Attention Capacity", "Identity Ultra", "Natural Skin", "Identity Flexible", "Small Dataset",
                                   "Large Dataset", "Full Body", "Multi-Identity", "5090 Maximum Speed"])
def test_photo_preset_through_training_plan(tmp_path, label):
    desc = get("krea2")
    models = {}
    for mf in desc.model_files:
        path = tmp_path / (mf.pref_key + ".safetensors")
        path.touch()
        models[mf.pref_key] = str(path)
    for name in ("alpha", "beta"):
        folder = tmp_path / name
        folder.mkdir()
        Image.new("RGB", (128, 128)).save(folder / "a.png")
        (folder / "a.txt").write_text(name + ", a photo of a person")
    preset = next(p for name, p in desc.presets if label in name)
    base = {r["key"]: r["default"] for s in form.form(desc)["sections"] for r in s["rows"] if r}
    base.update(LORA_NAME="id", LORA_OUTPUT_DIR=str(tmp_path), DATASET_CONFIG=str(tmp_path / "d.toml"),
                SAMPLE_PROMPT="a photo", FAMILY_CONCEPT_DIR=str(tmp_path / "beta"),
                FAMILY_DOP_TRIGGER="alpha", FAMILY_DOP_TRIGGER2="beta", FAMILY_DOP_CLASS="person", FAMILY_DOP_CLASS2="person")
    values = form.apply_preset(desc, {**form.DEFAULTS, **base}, preset)
    assert not values["KREA2_CALIBRATE"] and not values["KREA2_SCORE"]
    if label == "Identity Ultra":
        values["KREA2_CALIBRATE"] = True
    inputs = form.inputs(desc, values, models=models, python="python", repo_dir=".",
                         image_folder=str(tmp_path / "alpha"), cache_root=str(tmp_path / "c"),
                         samples_dir=str(tmp_path / "s"))
    plan = launch.plan(desc, inputs)
    assert not plan.problems
    cmd = plan.stages[-1].cmd
    assert "--native_gqa" in cmd
    assert ("--krea2_attention_only" in cmd) == label.startswith("Attention ")
    assert int(cmd[cmd.index("--network_dim") + 1]) == preset["NETWORK_DIM"]
    assert ("--face_weight" in cmd) == (label in ("Identity Ultra", "Full Body"))
    assert ("--dop" in cmd) == (label == "Multi-Identity")
    if label == "Identity Ultra":
        assert cmd[cmd.index("--krea2_lab") + 1] == "profile,score,pair,calibrate"
        assert cmd[cmd.index("--krea2_raw_every") + 1] == "3"
    if label == "5090 Maximum Speed":
        assert cmd[cmd.index("--precision") + 1] == "int8"
