"""Smart training advice never writes to the dataset or modifies a live job."""
from PIL import Image
import pytest

from fizgig.families import form, launch
from fizgig.families.registry import get
from fizgig.krea2 import coach, intelligence, smart_identity as smart


def recipe(n, trigger="alpha", values=None):
    rows = [dict(name=f"{i}.jpg", rank=i+1, flags=[], mp=.55 if n < 16 else 1.2,
                 tags=["distant", "front", "neutral", "upright"]) for i in range(n)]
    review = dict(rows=rows, advice=dict(missing=[], angles={}, suggested=[]))
    return smart.recommend(review, dict(total=n, issues=[]), dict(frequent=[]), values or {}, trigger)


def test_caption_and_mask(tmp_path):
    files = [tmp_path / f"{i}.png" for i in range(3)]
    for p in files:
        p.with_suffix(".txt").write_text("alpha, brown eyes and BROWN EYES")
    assert smart.caption_hints(files, ".txt", "alpha")["frequent"] == [dict(trait="brown eyes", count=3)]
    Image.new("L", (60, 40)).save(files[0])
    assert "weak" in smart.face_mask(files[0], (60, 40), [0, 0, 20, 20])
    assert "mismatch" in smart.face_mask(files[0], (40, 40), [0, 0, 20, 20])


def test_constraints():
    assert not recipe(2)["patch"]
    assert not recipe(20, "")["patch"]
    v = dict(MASKED_TRAINING=True, KREA2_IDENTITY_PROMPTS="custom", LORA_NAME="stay")
    r = recipe(20, values=v)
    assert "KREA2_IDENTITY_PROMPTS" not in r["patch"] and "LORA_NAME" not in r["patch"]
    assert not r["patch"]["FACE_BOOST"]
    assert r["dominant"]["expression"] == 20 and len(v) == 3


@pytest.mark.parametrize("n", [9, 32])
def test_real_launch(tmp_path, n):
    desc = get("krea2")
    models = {}
    for f in desc.model_files:
        path = tmp_path / (f.pref_key + ".safetensors")
        path.touch()
        models[f.pref_key] = str(path)
    folder = tmp_path / "a"
    folder.mkdir()
    Image.new("RGB", (256, 256)).save(folder / "a.png")
    (folder / "a.txt").write_text("alpha, a photo of one person")
    preset = next(p for name, p in desc.presets if "Smart Identity 5090" in name)
    base = {r["key"]: r["default"] for s in form.form(desc)["sections"] for r in s["rows"] if r}
    base.update(LORA_NAME="id", LORA_OUTPUT_DIR=str(tmp_path), DATASET_CONFIG=str(tmp_path / "d.toml"),
                SAMPLE_PROMPT="a photo", CAPTION_TRIGGER_WORD="alpha")
    values = form.apply_preset(desc, {**form.DEFAULTS, **base}, preset)
    values.update(recipe(n, values=values)["patch"])
    assert str(values["OPTIMIZER_TYPE"]).lower() == "muon"
    inputs = form.inputs(desc, values, models=models, python="python", repo_dir=".", image_folder=str(folder),
                         cache_root=str(tmp_path / "c"), samples_dir=str(tmp_path / "s"))
    plan = launch.plan(desc, inputs)
    assert not plan.problems
    cmd = plan.stages[-1].cmd
    assert "--native_gqa" in cmd and ("--face_weight" in cmd) == (n >= 16)
    assert int(cmd[cmd.index("--network_dim")+1]) == (16 if n < 16 else 32)
    assert values["KREA2_CALIBRATE"] and values["KREA2_SCORE"] and not values["KREA2_STOP"]


def checks():
    rows = []
    for i in range(1, 8):
        part = dict(face=.7 if i <= 4 else .6, clip=.31)
        rows.append(dict(epoch=i, modes=dict(turbo=dict(**part, per_prompt=[part, part])), signature="x",
                         recipe=dict(turbo=1, seeds=[7, 8])))
    return rows


def test_guidance_gaps_and_decline():
    rows = checks()
    assert coach.timeline(rows, "turbo")[-1]["action"] == "Review stop"
    rows[-2]["signature"] = "y"
    assert coach.timeline(rows, "turbo")[-1]["action"] == "Wait"
    rows[-1]["modes"].clear()
    assert "missing" in coach.timeline(rows, "turbo")[-1]["why"]


def test_previews(tmp_path):
    rows = checks()
    h = intelligence.health(rows)
    folder = tmp_path / "sample"
    folder.mkdir()
    def pairs():
        return coach.matched(tmp_path, "a", rows, h)
    for i in (1, 7):
        (folder / f"a_e{i:06d}_00_20261219123456_7.png").touch()
        (folder / f"a_e{i:06d}_01_20261219123456_9.png").touch()
    assert len(pairs()) == 1
    (folder / "a_e000001_00_20261219123457_7.png").touch()
    assert not pairs()
    rows[0]["preview_files"] = ["a_e000001_00_20261219123457_7.png"]
    assert len(pairs()) == 1
    rows[0]["signature"] = "changed"
    assert not pairs()
