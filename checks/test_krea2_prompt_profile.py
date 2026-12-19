"""CPU tests for the prompt-aware Krea 2 search. No downloaded models or external files."""
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

from PIL import Image
import pytest
import torch
from safetensors.torch import save_file

from fizgig.families.registry import get
from fizgig.krea2 import prompt_profile as pp
from fizgig.web import auto_profile as web


@pytest.fixture
def options(tmp_path):
    photo = tmp_path / "ref.png"
    Image.new("RGB", (16, 16), "teal").save(photo)
    source = tmp_path / "input.safetensors"
    save_file({"a": torch.ones(1)}, str(source), metadata={
        "ss_architecture": get("krea2").arch_id, "modelspec.trigger_phrase": "zqexample"})
    return dict(lora=str(source), photos=[str(photo)], input="file", kind="person", strength=1.2)


def test_standalone(options):
    settings = web.standalone(options, 768)
    assert settings["auto"]["epoch"] is None
    assert settings["prompt"].startswith("zqexample, ")
    assert "zqexample" not in settings["class_prompt"]
    for kind in web.SUITES:
        job = web.standalone(dict(options, kind=kind, subject="toy car"), 1024)
        assert len(job["auto"]["scenes"]) == 6
        assert all(row["contrast"] for row in job["auto"]["scenes"])
        if kind == "object":
            assert "toy car" in job["prompt"]
    with pytest.raises(ValueError):
        web.standalone(dict(options, photos=options["photos"] * 2), 768)
    with pytest.raises(ValueError):
        web.standalone(dict(options, strength=float("nan")), 768)
    with pytest.raises(ValueError):
        web.standalone(dict(options, lora=options["photos"][0]), 768)


@pytest.mark.parametrize("prompts", ["one\ntwo\nthree", "one\ntwo\nTHREE\nthree", "a|a\nb\nc\nd",
                                      "one |\ntwo\nthree\nfour", "one\nZqEXAMPLE, tea\nthree\nfour",
                                      "one|two\ntwo\nthree\nfour", "one|two|three\nfour\nfive\nsix"])
def test_no_trigger_or_search_leakage(options, prompts):
    with pytest.raises(ValueError):
        web.standalone(dict(options, prompts=prompts), 768)


def pair(scene, plain, **params):
    row = dict(scene=scene, seed=23, plain=plain, prompt=.31, similarity=.32 if plain else .65,
               margin=.004, valid=True, view="three-quarter")
    row.update(params)
    return row


def test_prompt_is_a_gate():
    scenes = [dict(prompt="three-quarter portrait", contrast="frontal view"),
              dict(prompt="a red umbrella", contrast="a green umbrella")]
    before = [pair(i, p) for i in range(2) for p in (False, True)]
    good = [dict(r, prompt=.315, similarity=.67 if not r["plain"] else .31) for r in before]
    assert pp.compare(before, good, scenes)["passed"]
    for loss in (dict(prompt=.304), dict(seed=999), dict(margin=-.001), dict(view="front"),
                 dict(valid=False), dict(similarity=None), dict(prompt=float("nan")), dict(margin=None)):
        after = [dict(r) for r in good]
        after[0].update(loss)
        assert not pp.compare(before, after, scenes)["passed"]
    good[1]["similarity"] = .36
    assert not pp.compare(before, good, scenes)["passed"]
    assert not pp.compare(before, before, scenes)["passed"]


def test_real_block_norms():
    norms = {"a": 2., "b": 4., "c": .5}
    weights = pp.normalize({"b": 1.2, "a": .8}, norms)
    before = sum(n*n for n in norms.values())
    assert sum((weights.get(k, 1.)*n)**2 for k, n in norms.items()) == pytest.approx(before, rel=2e-6)
    assert weights["b"] > weights["c"] > weights["a"]
    assert max(pp.strength_grid(1.2)) > 1.2
    assert max(pp.strength_grid(2.)) <= 2.


class Engine:
    def __init__(self, path, broken=False):
        self.source, self.broken = path, broken
        self.net = self
        self.primary_block_ids = {"a", "b", "c"}
        self.baked = {}
        self.swaps = []
        self.events = []

    def default_state(self, w, h):
        return NS(blocks={k: NS(primary_strength=1.) for k in self.primary_block_ids})

    def block_groups(self):
        return [NS(label=x, blocks=[NS(id=x, label=x)]) for x in sorted(self.primary_block_ids)]

    def set_enabled(self, *args):
        pass

    def encode(self, prompts, size):
        assert len(prompts) == len(set(prompts)) and len(prompts) in (12, 20)

    def generate_preview(self, state, **kw):
        self.events.append(kw)
        image = Image.new("RGB", (8, 8), "blue")
        image.info["mix"] = self.baked.get("a", state.blocks["a"].primary_strength)
        image.info["scale"] = state.primary_scale
        image.info["plain"] = not kw["prompt"].startswith("zqexample, ")
        return image

    def save_repaired(self, path, state, include_donor):
        weights = {k: bs.primary_strength for k, bs in state.blocks.items() if bs.primary_strength != 1.}
        Path(path).write_text(json.dumps({"a": .02} if self.broken else weights))
        return dict(dropped_blocks=[], rescaled_blocks=list(weights), use_at=state.primary_scale)

    def swap_primary_weights(self, path):
        self.swaps.append(path)
        self.baked = {} if path == self.source else json.loads(Path(path).read_text())
        return True


class Score:
    views = {"visual": 1}

    def __init__(self, goal):
        self.goal = goal

    def __call__(self, image, scene):
        value = image.info["mix"] - 1 if self.goal == "blocks" else image.info["scale"] - 1.2
        return dict(prompt=.32 + value * .14, similarity=.25 if image.info["plain"] else .6,
                    margin=.02 + value * .03, view="visual", background=False)


@pytest.mark.parametrize(("goal", "broken", "depth"), [("blocks", False, "quick"), ("blocks", True, "quick"),
                                                         ("strength", False, "deep"), ("blocks", False, "ultimate")])
def test_held_out_export(options, tmp_path, goal, broken, depth):
    from fizgig.krea2.auto_profile import LiveReport
    from fizgig.families.block_profile import write_report
    two_way = depth != "quick"
    job = web.standalone(dict(options, depth=depth, kind="style", two_way=two_way), 768)
    job["plan"] = {"dit_path": "test.safetensors"}
    job["export_root"] = str(tmp_path / "output")
    engine = Engine(job["lora"], broken)
    page = tmp_path / "report.html"
    live = LiveReport(page, job)
    stats = dict(rank_for={.9: 2, .95: 2, .99: 2}, max_rank=2, modules=3, retained={2: 1.},
                 blocks={k: dict(norm=1., retained={2: 1.}) for k in engine.primary_block_ids})
    before = Path(job["lora"]).read_bytes()
    steps = []
    data = pp.optimize(engine, job, stats, lambda d, n, t: steps.append((d, n)), live, Score(goal))
    assert steps[-1] == (data["renders"], data["renders"])
    assert all(0 < d <= n for d, n in steps)
    assert engine.swaps[-1] == job["lora"] and before == Path(job["lora"]).read_bytes()
    assert not list(tmp_path.rglob("*.pending"))
    assert len(data["original"]) == (16 if two_way else 8) * len(pp.DEPTHS[depth][1])
    assert {x["scene"] for x in data["original"]} == set(range(2, 10 if two_way else 6))
    if broken:
        assert not data["exports"] and not data.get("winner")
    elif goal == "strength":
        assert data["use_at"] > 1.2 and data["winner"] and not data["exports"]
    else:
        assert len(data["exports"]) == 1
        assert Path(data["exports"][0]["path"]).is_relative_to(job["export_root"])
    live.update("trial <1>", 3, 20)
    assert "trial &lt;1&gt;" in page.read_text("utf8")
    data["scenes"][2]["prompt"] = "<script>unsafe</script>"
    _, side = write_report(get("krea2"), job["lora"], stats, None, str(page), {}, auto=data)
    text = page.read_text("utf8")
    assert "Prompt adherence" in text and "matched scenes" in text and "<script>unsafe" not in text
    report = json.loads(Path(side).read_text("utf8"))
    assert report["profile_kind"] == "rendered"
    assert ("Did the image follow the change?" in text) == two_way
    assert {entry["category"] for entry in report["top_active_blocks"]} == {"prompt"}
    assert "thumbs" not in report["auto_profile"]
    assert math.isfinite(report["auto_profile"]["baseline"]["prompt"])


def test_native_export_round_trip(tmp_path):
    """Use the real Studio save/swap paths with a tiny CPU transformer and two actual Krea block names."""
    from safetensors.torch import load_file
    from fizgig.families.lora import FamilyLoRA

    desc = get("krea2")
    engine = desc.make_workbench_engine()
    engine.device = "cpu"
    engine.pipeline = object()
    engine.dit = torch.nn.Module()
    engine.dit.blocks = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for block in engine.dit.blocks:
        block.attn = torch.nn.Module()
        block.attn.wq = torch.nn.Linear(8, 8, bias=False)
    engine.net = FamilyLoRA(engine.dit, engine.driver, device="cpu")
    tensors = {}
    names = ["blocks.0.attn.wq", "blocks.1.attn.wq"]
    for name in names:
        down, up, alpha = engine.net._keys(name)
        tensors.update({down: torch.ones(2, 8), up: torch.ones(8, 2), alpha: torch.tensor(2.)})
    path = str(tmp_path / "small.safetensors")
    save_file(tensors, path, metadata={"ss_architecture": desc.arch_id})
    engine.load_primary(path)
    state = engine.default_state(768, 768)
    state.primary_scale = 1.2
    values = [1.125, .875]
    for i, value in enumerate(values):
        state.blocks[f"block_{i}"].primary_strength = value
    pending = str(tmp_path / "trial.pending")
    summary = engine.save_repaired(pending, state, include_donor=False)
    assert set(summary["rescaled_blocks"]) == {"block_0", "block_1"}
    assert summary["use_at"] == 1.2 and not summary["strengths_baked"]
    assert engine.swap_primary_weights(pending)
    saved = load_file(pending)
    for name, value in zip(names, values):
        down, up, alpha = engine.net._keys(name)
        product = saved[up].float() @ saved[down].float() * (float(saved[alpha]) / 2)
        assert torch.allclose(product, torch.full_like(product, 2 * value))
    assert engine.swap_primary_weights(path)
    assert all(torch.equal(tensors[k], v) for k, v in load_file(path).items())


def test_two_way_removes_caption_bias(options):
    with pytest.raises(ValueError, match="alternative"):
        web.standalone(dict(options, two_way=True, prompts="a|b\nc|d\ne\nf"), 768)
    job = web.standalone(dict(options, two_way=True, prompts="a|b\nc|d\ne|f\ng|h"), 768)
    scenes = job["auto"]["scenes"]
    assert scenes[4] == dict(prompt="f", contrast="e", reverse_of=2)
    before = [pair(i, p, margin=.006 if i < 4 else -.005) for i in range(2, 6) for p in (False, True)]
    biased = [dict(r, prompt=.32, margin=.006 if r["scene"] < 4 else -.006) for r in before]
    assert not any(pp.responses(biased, scenes).values())
    assert not pp.compare(before, biased, scenes)["passed"]
    changed = [dict(r, prompt=.32, margin=.01) for r in before]
    assert pp.compare(before, changed, scenes)["passed"]
    # One lost switch despite an overall gain.
    changed[4]["margin"] = -.012
    assert "Lost a previously correct two-way response" in pp.compare(before, changed, scenes)["reasons"]
    before[-1]["seed"] = before[-2]["seed"] = 123
    assert not pp.compare(before, [dict(r, prompt=.32, margin=.01) for r in before], scenes)["passed"]


def test_two_way_retries_both_directions(options, tmp_path):
    job = web.standalone(dict(options, two_way=True, kind="object", subject="vase"), 768)
    job["plan"] = {"dit_path": "test.safetensors"}
    engine = Engine(job["lora"])
    scorer = Score("blocks")
    missed = False

    def score(image, scene):
        nonlocal missed
        row = scorer(image, scene)
        if not missed and scene.get("reverse_of") == 2:
            row["similarity"] = None
            missed = True
        return row

    score.views = scorer.views
    data = pp.optimize(engine, job, {"blocks": {k: dict(norm=1.) for k in engine.primary_block_ids}},
                       lambda *args: None, None, score)
    assert data["retries"] == [dict(scene=2, seed=7919)]
    assert data["winner"]
    for rows in [data["original"]] + [t["rows"] for t in data["trials"] if "rows" in t]:
        assert {r["seed"] for r in rows if r["scene"] in (2, 6)} == {107919}
        assert {r["seed"] for r in rows if r["scene"] not in (2, 6)} == {7919}
