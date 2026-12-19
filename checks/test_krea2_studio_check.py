"""CPU-only coverage for V4 diagnostics, target layouts and cache limits."""
import pytest
import torch
from PIL import Image, ImageDraw

from fizgig.families.registry import get
from fizgig.krea2 import checkpoints as cp, dataset_review as dr, profile_runtime, studio_check
from fizgig.web import krea2_lab


def test_matching_checks_and_diagnostic_window():
    rows = []
    for e, face, clip in [(14, .434, .337), (19, .471, .332), (23, .519, .321), (26, .518, .326)]:
        scores = dict(face=face, clip=clip, per_prompt=[dict(face=face, clip=clip, view="front")])
        rows.append(dict(epoch=e, modes=dict(turbo=scores), signature="abc", scoring_text=["three-quarter view"]))
    assert [p["epoch"] for p in cp.candidates(rows)] == [26, 23, 19]
    assert "0/4" in cp.diagnostics(rows)["warnings"][0]
    rows.append(dict(epoch=28, signature="def", modes={}))
    assert not cp.diagnostics(rows)
    rows[-1]["signature"] = "abc"
    rows[-1]["modes"]["turbo"] = dict(face=float("nan"), clip=.5)
    assert cp.diagnostics(rows)["checks"] == 4
    assert cp.performance(dict(settings=dict(epochs=10), profile=[dict(seconds=12, epoch=5)]))["remaining"] == 60


def test_mask_hints_and_copy_index(tmp_path):
    photo = tmp_path / "photo.png"
    Image.new("RGB", (64, 64), "red").save(photo)
    mask = Image.new("L", (64, 64))
    draw = ImageDraw.Draw(mask)
    draw.rectangle((4, 7, 22, 35), fill=255)
    draw.rectangle((46, 5, 60, 36), fill=255)
    path = tmp_path / "photo-masklabel.png"
    mask.save(path)
    assert dr.mask_warning(path, (64, 64)) == "separate regions"
    assert dr.mask_warning(path, (28, 64)) == "dimensions differ"
    info = krea2_lab.inspect_dataset(tmp_path, {}, "demo")
    assert info["masked"] == info["total"] == 1
    assert any("separate regions" in str(r) for r in info["issues"])
    index = dr.CopyIndex(tmp_path)
    assert index.match(Image.new("RGB", (4, 4), "red")) == "photo.png"
    assert not index.match(Image.new("RGB", (4, 4), "blue"))


def test_reference_split_and_weights():
    rows = [dict(rank=i+1, name=str(i), tags=["medium", angle], background_group=i, clothes_group=i)
            for i, angle in enumerate(["front"]*7 + ["image left", "image right"])]
    rows.append(dict(name="copy", source="0"))
    result = dr.balance(rows)
    assert set(result["suggested"]) == {"0", "7", "8"}
    assert "copy" in result["held"] and not result["missing"]
    assert rows[0]["weight_hint"] < rows[8]["weight_hint"]


def test_attention_only_native_forward_and_gradients():
    from fizgig.families.lora import FamilyLoRA
    desc = get("krea2")
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for block in model.blocks:
        block.attn = torch.nn.Module()
        for name in ("wq", "wk", "wv", "wo", "gate"):
            setattr(block.attn, name, torch.nn.Linear(4, 4, bias=False))
        block.mlp = torch.nn.Module()
        block.mlp.gate = torch.nn.Linear(4, 4, bias=False)
    model.requires_grad_(False)
    net = FamilyLoRA(model, desc.load_driver(), device="cpu")
    with pytest.raises(ValueError, match="Select at least"):
        net.add_trainable(2, 2, blocks={"io"}, krea2_attention_only=True)
    net.add_trainable(2, 2, blocks={"block_0"}, krea2_attention_only=True)
    assert len(net.trainable_modules()) == 5
    assert all(k.startswith("blocks.0.attn.") for k in net._trainable_scale)
    y = model.blocks[0].attn.wq(torch.ones(2, 4))
    y.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def test_profile_waits_for_free_memory_and_records_failures(tmp_path):
    from fizgig.web.auto_profile import memory_wait
    from fizgig.krea2.auto_profile import LiveReport
    plan = dict(device="cuda", blocks_to_swap="auto")
    stats = dict(device_name="NVIDIA RTX 5090", vram=[26*2**30, 32*2**30])
    assert "6.0 GiB free" in memory_wait(plan, stats)
    assert not memory_wait(dict(plan, blocks_to_swap=12), stats)
    assert not memory_wait(plan, dict(stats, vram=[10*2**30, 32*2**30]))
    path = tmp_path / "preview.html"
    live = LiveReport(path, dict(lora="example", size=768, auto=dict(strength=1)))
    live.update("Loading model")
    live.update("Problem <model>", stopped=True)
    text = path.read_text(encoding="utf8")
    assert "Loading model" in text and "&lt;model&gt;" in text and 'http-equiv="refresh"' not in text


def test_cache_budget_and_grid():
    gib = 2**30
    assert profile_runtime.cache_plan([gib, gib, gib], 7*gib) == []
    assert profile_runtime.cache_plan([gib, gib, gib], 8*gib) == [0]
    assert profile_runtime.cache_plan([gib, gib, gib], 15*gib) == [0, 1]
    grid = dict(ranks="32,64", rates="5e-5", areas=["Full Model"], epochs=5, compare_attention=True)
    jobs = krea2_lab.trials(get("krea2"), dict(LORA_NAME="test"), grid)
    assert len(set(j["LORA_NAME"] for j in jobs)) == 4
    assert sum(j["KREA2_ATTENTION_ONLY"] for j in jobs) == 2
    paired = krea2_lab.trials(get("krea2"), dict(LORA_NAME="test", KREA2_STOP=True), dict(grid, compare_dop=True))
    assert len(paired) == 8 and sum(j["FAMILY_DOP"] for j in paired) == 4
    assert not any(j["KREA2_STOP"] for j in paired)
    with pytest.raises(ValueError, match="one subject"):
        krea2_lab.trials(get("krea2"), dict(LORA_NAME="test", FAMILY_MULTICONCEPT=True), dict(grid, compare_dop=True))


def test_separate_scenes_and_no_trigger():
    spec = dict(subject="person", scenes=[], trigger="demo", depth="ultimate")
    studio_check.setup(spec)
    assert len(spec["scenes"]) == 8 and all(s["details"] for s in spec["scenes"])
    with pytest.raises(ValueError):
        studio_check.setup(dict(subject="person", scenes=[], trigger="yellow", depth="quick"))
