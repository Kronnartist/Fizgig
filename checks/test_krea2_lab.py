"""Krea 2 experiments, monitor and queue. No downloads or training data required."""
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from fizgig.families import form, launch
from fizgig.families.registry import get
from fizgig.krea2.lab import Lab, verdict
from fizgig.web import krea2_lab as web, queue


def sample(epoch, face, clip, signature="one"):
    return dict(epoch=epoch, face=face, clip=clip, balance=face * 0.5 + clip, signature=signature)


def test_recommendations_and_decline_require_consistent_results():
    rows = [sample(1, .45, .35), sample(2, .61, .24), sample(3, .58, .33)]
    assert verdict(rows) == dict(best=3, likeness=2, adherence=1, declining=False)
    tail = [sample(i, .58, .28) for i in (4, 5, 6)]
    assert not verdict(rows + tail[:2])["declining"]
    assert verdict(rows + tail)["declining"]
    assert not verdict(rows + [tail[0], {"epoch": 5}, tail[2]])["declining"]
    changed = verdict(rows + tail[:2] + [sample(6, .5, .22, "two")])
    assert changed["best"] == 6 and not changed["declining"]
    assert not verdict(rows + tail[:2] + [sample(6, .59, .34)])["declining"]


@pytest.mark.parametrize("stop", [False, True])
def test_resume_preserves_comparable_history_and_stop_is_optional(tmp_path, stop):
    flags = {"score", "profile"} | ({"stop"} if stop else set())
    lab = Lab(tmp_path, "id", flags, tmp_path, 0, {})
    lab.profile(3, 1, 10, 2**30, 2**31)
    for i in (3, 4, 5, 6):
        if i == 6:
            lab = Lab(tmp_path, "id", flags, tmp_path, 5, {})
        lab.scorer = SimpleNamespace(names=["ref.jpg"], sources=["ref"], measure=lambda *_: {
            "face": .5, "clip": .3 if i == 3 else .24, "balance": .55 if i == 3 else .49})
        lab.evaluate(i, ["a"], ["prompt"], {"seed": 42}, True, None)
    assert lab.stop is stop
    data = json.loads(lab.path.read_text())
    assert data["best"] == 3 and data["declining"]
    assert data["profile"][0]["ms"] == 100
    assert data["profile"][0]["reserved"] == 2
    assert len(Lab(tmp_path, "id", flags, tmp_path, 4, {}).report["checks"]) == 2


def test_failed_scoring_or_pair_is_nonfatal(tmp_path):
    def fail(*_):
        raise ValueError("No face")
    lab = Lab(tmp_path, "id", {"score", "stop", "pair"}, tmp_path, 0, {})
    lab.scorer = SimpleNamespace(names=["ref"], sources=["ref"], measure=fail)
    lab.evaluate(8, ["preview"], ["prompt"], {}, False, fail)
    row = lab.report["checks"][0]
    assert row["score_error"] == "No face" and "Turbo" in row["pair_error"]
    assert not lab.stop and "best" not in lab.report


def test_raw_turbo_order_and_history(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (128, 64), "red").save(a)
    Image.new("RGB", (128, 64), "blue").save(b)
    lab = Lab(tmp_path, "id", {"pair"}, tmp_path, 0, {})
    lab.evaluate(2, [b], ["test"], {}, True, lambda _: a)
    rec = dict(lora="id", family="krea2", output_dir=str(tmp_path))
    reports = web.reports([rec, rec, dict(rec, family="klein")])
    assert len(reports) == 1
    with Image.open(reports[0]["checks"][0]["pair"]) as image:
        assert image.getpixel((10, 45)) == (255, 0, 0)
        assert image.getpixel((200, 45)) == (0, 0, 255)


def test_dataset_review_does_not_edit_photos_or_captions(tmp_path):
    for name in ["a", "b"]:
        Image.new("RGB", (100, 200), "red").save(tmp_path / (name + ".png"))
    (tmp_path / "a.txt").write_text("red coat")
    (tmp_path / "bad.png").write_text("broken")
    snapshot = {p: p.read_bytes() for p in tmp_path.iterdir()}
    report = web.inspect_dataset(tmp_path, {}, "xyz")
    assert report["total"] == 3
    assert report["ratios"] == {"portrait": 2}
    assert len(report["issues"]) == 5
    assert snapshot == {p: p.read_bytes() for p in tmp_path.iterdir()}


GRID = dict(areas=["Full Model", "Early + middle"], ranks="8,16", rates="5e-5,1e-4", epochs=8)


def test_trials_launch_actual_block_selection_and_controls(tmp_path):
    desc = get("krea2")
    models = {}
    for mf in desc.model_files:
        path = tmp_path / (mf.pref_key + ".safetensors")
        path.touch()
        models[mf.pref_key] = str(path)
    folder = tmp_path / "pics"
    folder.mkdir()
    Image.new("RGB", (128, 128)).save(folder / "a.png")
    (folder / "a.txt").write_text("test")
    preset = next(p for name, p in desc.presets if "Identity 5090" in name)
    base = {r["key"]: r["default"] for s in form.form(desc)["sections"] for r in s["rows"] if r}
    base = form.apply_preset(desc, {**form.DEFAULTS, **base}, preset)
    assert base["KREA2_PROFILE"] and int(base["NETWORK_DIM"]) == 32 and float(base["DATASET_MEGAPIXELS"]) == 1
    base.update(LORA_NAME="id", LORA_OUTPUT_DIR=str(tmp_path), DATASET_CONFIG=str(tmp_path / "d.toml"),
                SAMPLE_PROMPT="a person --seed 123", KREA2_SCORE=True, KREA2_STOP=True, KREA2_PAIR=True)
    jobs = web.trials(desc, base, GRID)
    assert len({j["LORA_NAME"] for j in jobs}) == 8
    assert all(j["NETWORK_DIM"] == j["NETWORK_ALPHA"] and not j["ADAPTIVE_LR"] for j in jobs)

    def plan(values):
        return launch.plan(desc, form.inputs(desc, values, models=models, python="python", repo_dir=".",
                                             image_folder=str(folder), cache_root=str(tmp_path / "c"),
                                             samples_dir=str(tmp_path / "s")))

    for v in jobs:
        result = plan(v)
        assert not result.problems
        cmd = result.stages[-1].cmd
        assert "--native_gqa" in cmd
        assert cmd[cmd.index("--krea2_lab") + 1] == "profile,score,stop,pair"
        assert cmd[cmd.index("--network_dim") + 1] == v["NETWORK_DIM"]
        assert float(cmd[cmd.index("--learning_rate") + 1]) == float(v["LEARNING_RATE"])
        if v["TARGET_LAYERS"] == "Full Model":
            assert "--train_blocks" not in cmd
        else:
            assert cmd[cmd.index("--train_blocks") + 1].split(",") == [f"block_{i}" for i in range(18)]
    identity = plan({**base, "KREA2_IDENTITY_PROMPTS": "front --seed 77\n# comment\n{trigger}, side",
                     "CAPTION_TRIGGER_WORD": "subject", "SAMPLE_PROMPT": "outdoors\nwide --seed 50",
                     "SAMPLE_SEED": "23"})
    assert not identity.problems
    cmd = identity.stages[-1].cmd
    assert "--krea2_identity_first" in cmd
    assert cmd[cmd.index("--krea2_identity_count") + 1] == "2"
    assert cmd[cmd.index("--sample_prompt_seeds") + 1] == "77,1235,23,50"
    prompt_file = cmd[cmd.index("--sample_prompts") + 1]
    assert dict(identity.files)[prompt_file].splitlines() == ["front", "subject, side", "outdoors", "wide"]
    manual = plan({**base, "KREA2_IDENTITY_FIRST": False}).stages[-1].cmd
    assert "--krea2_identity_first" not in manual and "--krea2_identity_count" not in manual
    assert plan({**base, "KREA2_IDENTITY_PROMPTS": "# only comments"}).problems

    legacy = dict(base)
    legacy.pop("KREA2_VALIDATION", None)
    cmd = plan(legacy).stages[-1].cmd
    assert cmd[cmd.index("--krea2_raw_every") + 1] == "3"
    for label, interval in form.KREA2_VALIDATION.items():
        cmd = plan({**base, "KREA2_VALIDATION": label}).stages[-1].cmd
        if interval is None:
            assert "--krea2_raw_every" not in cmd
        else:
            assert cmd[cmd.index("--krea2_raw_every") + 1] == str(interval)
    for change in (dict(KREA2_SCORE=False), dict(SAMPLE_SEED="0"), dict(SAMPLE_ENABLED=False),
                   dict(FAMILY_TURBO_ON=False, FAMILY_TURBO_STRENGTH="0")):
        assert plan({**base, **change}).problems


@pytest.mark.parametrize("changes", [dict(rates="nan"), dict(epochs=-1), dict(ranks="0"), dict(areas=["bogus"]),
                                     dict(ranks="1,2,3,4"), dict(rates="inf")])
def test_bad_grid_rejected(changes):
    with pytest.raises(ValueError):
        web.trials(get("krea2"), {"LORA_NAME": "id"}, {**GRID, **changes})


def test_queue_is_held_and_atomic_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "QUEUE_FILE", str(tmp_path / "q.json"))
    monkeypatch.setattr(queue, "_q", dict(queue._q, items=[], for_pause=False, timer=None))
    jobs = [({}, "folder", name, "out") for name in ("one", "two")]
    with monkeypatch.context() as m:
        def full(*args):
            raise OSError("full")
        m.setattr(queue.os, "replace", full)
        with pytest.raises(OSError):
            queue.add_krea2_grid(jobs)
    assert not queue.status()["items"]
    queue.add_krea2_grid(jobs)
    with pytest.raises(ValueError):
        queue.add_krea2_grid(jobs)
    queue.load()
    assert queue.status()["held"]
    assert [j["lora"] for j in queue.status()["items"]] == ["one", "two"]
