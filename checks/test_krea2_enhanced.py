import pytest
import torch
from safetensors.torch import load_file, save_file
from types import SimpleNamespace

from fizgig.krea2 import benchmark, profile_enhanced as enhanced, profile_runtime
from fizgig.krea2.vision_judge import shared_features


def adapter(path, start="1", rank=2, alpha=1., bad=False, trigger="abc"):
    meta = dict(ss_training_started_at=start, ss_network_module="fizgig.families (krea2, lora)",
                ss_sd_model_name="test", ss_network_dim=str(rank), ss_trigger_word=trigger)
    x, y = torch.rand(rank, 7), torch.rand(6, rank)
    if bad:
        x[0, 0] = float("inf")
    save_file({"linear.lora_down.weight": x, "linear.lora_up.weight": y,
               "linear.alpha": torch.tensor(alpha)}, str(path), metadata=meta)
    return y @ x * alpha/rank


def test_effective_delta(tmp_path):
    a, b, out = (tmp_path / n for n in ("a", "b", "out"))
    expected = (adapter(a, alpha=1.5) + adapter(b, alpha=4.)) * .5
    assert enhanced.blend(a, b, out) == 4
    t = load_file(out)
    actual = t["linear.lora_up.weight"] @ t["linear.lora_down.weight"] * t["linear.alpha"] / 4
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError):
        enhanced.blend(a, b, out)


@pytest.mark.parametrize("args", [dict(start="2"), dict(rank=3), dict(alpha=0.), dict(bad=True), dict(trigger="xyz")])
def test_incompatible_weights(tmp_path, args):
    a, b, out = (tmp_path / n for n in ("a", "b", "out"))
    adapter(a)
    adapter(b, **args)
    with pytest.raises(ValueError):
        enhanced.blend(a, b, out)
    assert not out.exists()


def test_unpaired_and_missing_evidence():
    scenes = [dict(category="A")]
    rows = [dict(on=on, plain=plain, seed=2, scene=0, prompt=.2, margin=.01, valid=not on,
                 similarity=None if on else .1, vision="uncertain" if on else "match")
            for on in (False, True) for plain in (False, True)]
    r = benchmark.summarize(rows, scenes)["overall"]
    assert r["total"] == r["uncertain"] == r["lost"] == 1
    assert r["leak_count"] == r["faces"] == 0 and r["identity"] is None and r["leakage"] is None
    for bad in (rows[:-1], rows + [rows[-1]]):
        with pytest.raises(ValueError):
            benchmark.summarize(bad, scenes)


def test_lab_benchmark_override():
    job = dict(auto=dict(strength=1.1, trigger="zqabc"))
    for bad in [0, 3, float("nan"), True, "2"]:
        with pytest.raises(ValueError):
            benchmark.configure(job, dict(benchmark_strength=bad), "person")
    assert job["auto"]["strength"] == 1.1
    benchmark.configure(job, dict(benchmark_strength=.85), "person")
    assert job["auto"]["strength"] == .85


def test_compare_same_evidence_only():
    rows = [dict(on=True, plain=False, scene=i, seed=2, prompt=.25, valid=True, similarity=.4, vision="match")
            for i in range(2)]
    a = dict(rows=rows, overall=dict(total=2), cohort="group")
    b = dict(a, rows=[dict(rows[1], valid=False, similarity=None, vision="alternative"), dict(rows[0], similarity=.5)])
    result = benchmark.comparison(a, b)
    assert result["identity"] == pytest.approx(.1)
    assert result["lost"] == result["lost_faces"] == result["paired"] == 1
    controls = [dict(rows[0], plain=True, on=False, similarity=.1), dict(rows[0], plain=True, similarity=.2)]
    result = benchmark.comparison(dict(a, rows=rows+controls), dict(b, rows=b["rows"] + [
        controls[0], dict(controls[1], similarity=.15)]))
    assert result["leak_count"] == 1 and result["leakage"] == pytest.approx(-.05)
    assert benchmark.comparison(a, dict(b, cohort="other")) is None
    assert benchmark.comparison(a, dict(b, rows=[rows[0]]*2)) is None


def test_clothed_portrait_pack():
    from fizgig.web.auto_profile import PORTRAITS, configure
    job = dict(auto=dict(trigger="zqabc", strength=1.), checkpoints=[{}, {}])
    configure(job, dict(version=4, kind="person", subject="adult person", enhanced=True, two_way=True,
                        prompts="\n".join(PORTRAITS)))
    spec = job["auto"]
    assert spec["solo_controls"] and spec["vision"]
    assert spec["audit_start"] == 10
    assert len({s["prompt"] for s in spec["scenes"] + spec["screen_scenes"] + spec["probe_scenes"]}) == 30


def test_neutral_portrait_controls():
    from fizgig.krea2.studio_check import setup
    spec = dict(scenes=[], subject="person", depth="quick", trigger="zxqq", enhanced=True)
    setup(spec)
    assert spec["solo_controls"] and len(spec["screen_scenes"]) == 4
    assert "sweater" in spec["screen_scenes"][0]["prompt"] and "side profile" in spec["screen_scenes"][2]["prompt"]
    assert "waist-up" in spec["scenes"][1]["prompt"]
    assert "adult person in a navy turtleneck" in spec["screen_scenes"][2]["prompt"]


def test_studio_retry_before_challengers_only(monkeypatch):
    from fizgig.krea2 import studio_check
    first, challenger = "a", "b"
    job = dict(lora=first, checkpoints=[dict(epoch=5, strength=1., path=first, role="current"),
                                       dict(epoch=4, strength=1., path=challenger, role="earlier")])
    data = dict(enhanced=True, thumbs={}, screen_scenes=[{}, {}])
    engine = SimpleNamespace(primary_block_ids=["one"], is_model_eq=lambda: False,
                             swap_primary_weights=lambda p: True, net=SimpleNamespace(set_enabled=lambda *a: None))
    monkeypatch.setattr(studio_check, "select", lambda runs, scenes: runs[1])
    def render(strength, tasks, label, images, **kwargs):
        images.extend(["img"]*len(tasks))
        return [dict(seed=s, scene=i, plain=p, prompt=.3, margin=.02, similarity=.5,
                     valid=not (label == "Studio E5" and s == studio_check.SEEDS[0]) and label != "Studio E4")
                for i, s, p in tasks]
    studio_check.check_epochs(engine, job, data, render, lambda s, w: s, None)
    assert len(data["studio_retries"]) == 1
    base, original, other = data["studio"]
    assert base["metrics"] and original["metrics"] and not other["metrics"]
    assert all(r["seed"] == 100000 + studio_check.SEEDS[0] for t in data["studio"] for r in t["rows"][:4])


def test_vram_guard(monkeypatch):
    freed = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4*2**30, 32*2**30))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append(1))
    engine = SimpleNamespace(device="cuda", generate_preview=lambda state, **kw: kw)
    runtime = profile_runtime.Runtime(engine, dict(auto=dict(version=4)), {})
    runtime.contexts["a"] = {"x": 1}
    assert runtime.generate({}, 17, "a", 768) == dict(seed=17, prompt="a", width=768, height=768)
    assert not runtime.contexts and runtime.telemetry["released"] == 1 and freed == [1]


def test_reuse_is_exact_and_scoped():
    calls = []

    class Model:
        def get_image_features(self, image, grid):
            calls.append(1)
            return image * 2

    model = Model()
    photo, size = torch.ones(4), torch.tensor([2, 2])
    with pytest.raises(InterruptedError):
        with shared_features(model):
            model.get_image_features(photo, size)
            model.get_image_features(photo.clone(), size)
            assert len(calls) == 1
            model.get_image_features(photo + 1, size)
            model.get_image_features(photo + 1, size + 2)
            assert len(calls) == 3
            raise InterruptedError()
    assert "get_image_features" not in vars(model)
    model.get_image_features(photo, size)
    assert len(calls) == 4
