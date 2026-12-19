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
        assert len(prompts) == len(set(prompts)) and len(prompts) in (12, 20, 28)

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


class Judge:
    def __init__(self, bad=False):
        self.bad = bad
        self.calls = 0

    def check(self, image, scene):
        self.calls += 1
        return "alternative" if self.bad and self.calls > 4 else "match"


def v3_job(options, tmp_path):
    job = web.standalone(dict(options, version=3, two_way=True, kind="style"), 768)
    model = tmp_path / "test.safetensors"
    model.write_bytes(b"fixed")
    job.update(profiles_dir=str(tmp_path), plan={"dit_path": str(model)}, export_root=str(tmp_path / "files"))
    return job


@pytest.mark.parametrize("bad", [True, False])
def test_v3_release_requires_fresh_scenes_and_vision(options, tmp_path, bad):
    from fizgig.families.block_profile import write_report
    job = v3_job(options, tmp_path)
    engine = Engine(job["lora"])
    engine.encode = lambda texts, size: None
    stats = dict(rank_for={.9: 2, .95: 2, .99: 2}, max_rank=2, modules=3, retained={2: 1.},
                 blocks={k: dict(norm=1., retained={2: 1.}) for k in engine.primary_block_ids})
    judge = Judge(bad)
    data = pp.optimize(engine, job, stats, lambda d, n, m: None, None, Score("blocks"), judge)
    assert data["audit_start"] == 10
    assert judge.calls >= 8
    valid = {r["scene"] for r in data["original"]}
    audit = data["audit"]["runs"]
    assert {r["scene"] for r in audit[0]["rows"]}.isdisjoint(valid)
    assert not {r["seed"] for r in audit[0]["rows"]} & {r["seed"] for r in data["original"]}
    assert data["telemetry"]["generated"] == data["renders"]
    assert bool(data["exports"]) != bad
    if bad:
        assert "reason" in data
    else:
        assert len(data["exports"]) == 1
        assert set(data["exports"][0]["roles"]) == {"Balanced", "Identity Max", "Creative"}
    _, path = write_report(get("krea2"), job["lora"], stats, None, str(tmp_path / "check.html"), {}, auto=data)
    assert not any("base64" in ln for ln in Path(path).read_text("utf8").splitlines())
    assert not list(tmp_path.rglob("*.pending"))


@pytest.mark.parametrize("condition", ["normal", "detail", "swap", "copy", "missing", "bad_swap", "failed_control", "enhanced", "preflight"])
def test_studio_screen_and_audit(options, tmp_path, monkeypatch, condition):
    from fizgig.families import block_profile
    job = v3_job(options, tmp_path)
    other = tmp_path / "second.safetensors"
    other.write_bytes(Path(job["lora"]).read_bytes())
    job.update(auto=dict(trigger="zqexample", epoch=26, strength=1., source="Lab"),
               auto_run_id="test", training_folder=str(tmp_path), checkpoints=[
                   dict(epoch=26, path=job["lora"], role="Current pick", strength=1.),
                   dict(epoch=19, path=str(other), role="Earlier", strength=1.)])
    web.configure(job, dict(version=4, kind="person", two_way=True, enhanced=condition in ("enhanced", "preflight")))
    if condition == "copy":
        Image.new("RGB", (8, 8), "blue").save(tmp_path / "duplicate.png")
    engine = Engine(job["lora"])
    engine.desc = get("krea2")
    engine.encode = lambda texts, size: None
    engine.is_model_eq = lambda: False
    engine.alt = False
    swap = engine.swap_primary_weights
    def replace(path):
        engine.alt = path != engine.source
        if path == str(other):
            engine.baked = {}
            return condition != "bad_swap"
        return swap(path)
    engine.swap_primary_weights = replace
    stats = dict(rank_for={.9: 2, .95: 2, .99: 2}, max_rank=2, modules=3, retained={2: 1.},
                 blocks={k: dict(norm=1., retained={2: 1.}) for k in engine.primary_block_ids})
    monkeypatch.setattr(block_profile, "weight_stats", lambda desc, path: dict(stats))
    def score(image, scene):
        row = Score("blocks")(image, scene)
        if condition == "preflight" and scene.get("category") == "Framing":
            row.update(similarity=None)
        if image.info["scale"] == 0 and condition == "missing":
            row.update(similarity=None)
        if condition in ("swap", "failed_control") and engine.alt and scene in job["auto"]["screen_scenes"]:
            row["prompt"] += .02
        if condition == "failed_control" and not engine.alt and scene.get("details"):
            row["prompt"] += .25
        return row
    score.views = {"front": 1}
    judge = Judge()
    def vote(image, scene):
        judge.calls += 1
        return "alternative" if condition == "detail" and "details" not in scene and judge.calls > 12 else "match"
    judge.check = vote
    progress = []
    def execute():
        return pp.optimize(engine, job, stats, lambda d, n, m: progress.append((d,n)), None, score, judge)
    if condition == "normal":
        from fizgig.krea2.profile_journal import Journal
        def interrupt(done, total, stage):
            if done == 5:
                raise InterruptedError()
        with pytest.raises(InterruptedError):
            pp.optimize(engine, job, stats, interrupt, None, score, judge)
        # One lookahead frame may have rendered without being journalled.
        del engine.events[5:]
        assert web.interrupted(tmp_path)[0]["version"] == 4
        fp = Journal(job).fingerprint
        assert Journal(dict(job, photo_signature="changed")).fingerprint != fp
        alternate = tmp_path / "different.safetensors"
        alternate.write_bytes(b"changed")
        altered = [job["checkpoints"][0], dict(job["checkpoints"][1], path=str(alternate))]
        assert Journal(dict(job, checkpoints=altered)).fingerprint != fp
    if condition == "bad_swap":
        with pytest.raises(ValueError, match="layouts"):
            execute()
        return
    data = execute()
    assert all(d <= n for d, n in progress)
    assert data["version"] == 4 and len(data["studio"]) == (2 if condition == "missing" else 3)
    hits = 5 if condition == "normal" else 0
    assert data["telemetry"]["cache_hits"] == hits
    assert data["telemetry"]["generated"] + hits == data["renders"]
    assert all(len(r["rows"]) == 24 for r in data["studio"])
    if condition == "missing":
        assert len(data["studio_retries"]) == 6
        assert all(engine.events[i]["seed"] == engine.events[i+24]["seed"] for i in range(24, 48))
    else:
        assert all(engine.events[i]["seed"] == engine.events[i+24]["seed"] for i in range(48))
    assert data["studio_epoch"] == (19 if condition in ("swap", "failed_control") else 26)
    if condition == "preflight":
        assert not data["probes"] and not data["trials"] and not data["exports"]
        assert "Unscorable independent test" in data["reason"]
    elif condition in ("copy", "missing"):
        assert "Cannot verify" in data["reason"]
        assert not data["exports"] and data["renders"] == 72
    else:
        assert judge.calls >= 24
        assert bool(data["exports"]) == (condition in ("normal", "swap", "enhanced"))
        if condition == "enhanced":
            assert len(data["effects"]) == 2 and len(data["effects"][0]["rows"]) == 6
            assert data["search_note"].startswith("Second seed")
            assert "skipped" in data["blend_note"]
            assert not {v["prompt"] for v in data["scenes"]} & {v["prompt"] for v in data["probe_scenes"]}
        if condition == "failed_control":
            assert data["epoch"] == 26 and any(r["id"] == -1 for r in data["audit"]["runs"])
        if condition == "detail":
            assert any("Scene details" in reason for r in data["audit"]["runs"] for reason in r.get("reasons", []))
    page, sidecar = block_profile.write_report(engine.desc, job["lora"], stats, None, str(tmp_path/"check.html"), {}, auto=data)
    assert "Studio checkpoint comparison" in Path(page).read_text("utf8")
    assert "base64" not in Path(sidecar).read_text("utf8")
    assert not list(tmp_path.rglob("*.pending"))


def test_identity_benchmark_roundtrip(options, tmp_path):
    from fizgig.families.block_profile import write_report
    from fizgig.krea2 import benchmark
    job = web.standalone(dict(options, benchmark=True, vision=True), 768)
    model = tmp_path / "test.safetensors"
    model.write_bytes(b"fixed")
    job.update(plan={"dit_path":str(model)}, profiles_dir=str(tmp_path))
    engine = Engine(job["lora"])
    engine.encode = lambda texts, size: None
    stats = dict(rank_for={.9: 2, .95: 2, .99: 2}, max_rank=2, modules=3, retained={2: 1.},
                 blocks={k: dict(norm=1., retained={2: 1.}) for k in engine.primary_block_ids})
    def halt(d, total, note):
        if d == 6:
            raise InterruptedError()
    with pytest.raises(InterruptedError):
        benchmark.run(engine, job, halt, None, Score("strength"), Judge())
    assert web.interrupted(tmp_path)[0]["benchmark"]
    judge = Judge()
    data = benchmark.run(engine, job, lambda *args: None, None, Score("strength"), judge)
    assert data["renders"] == 120 and judge.calls == 60
    assert data["telemetry"]["cache_hits"] == 6
    assert len(data["groups"]) == 15 and data["overall"]["faces"] == 30
    assert data["overall"]["fit_delta"] > 0 and data["overall"]["leakage"] == 0
    assert not data["exports"]
    html, meta = write_report(get("krea2"), job["lora"], stats, None, str(tmp_path/"a_auto_mock.html"), {}, auto=data)
    assert "Identity benchmark" in Path(html).read_text("utf8")
    assert "base64" not in Path(meta).read_text("utf8")
    assert web.recent(tmp_path)[0]["overall"]["confirmed"] == 30
    assert not web.interrupted(tmp_path)
    with pytest.raises(ValueError, match="Unmatched"):
        benchmark.summarize(data["rows"][1:], data["scenes"])


def test_resume_only_matching_job(options, tmp_path):
    job = v3_job(options, tmp_path)
    engine = Engine(job["lora"])
    engine.encode = lambda texts, size: None
    stats = dict(blocks={k: dict(norm=1.) for k in engine.primary_block_ids})
    def stop(d, n, label):
        if d == 6:
            raise InterruptedError()
    with pytest.raises(InterruptedError):
        pp.optimize(engine, job, stats, stop, None, Score("blocks"), Judge())
    from fizgig.krea2.profile_journal import Journal
    restored = web.interrupted(tmp_path)
    assert len(restored) == 1 and restored[0]["kind"] == "style"
    match = web.standalone(dict(restored[0], version=3), restored[0]["size"])
    assert match["auto"] == job["auto"]
    previous = Journal(job).fingerprint
    assert previous != Journal(dict(job, size=1024)).fingerprint
    assert previous != Journal(dict(job, settings={"cfg": 1.5})).fingerprint
    frame = next(path for path in Journal(job).directory.glob("*.json") if path.name != "state.json")
    frame.write_text("{broken")
    engine.events.clear()
    data = pp.optimize(engine, job, stats, lambda *args: None, None, Score("blocks"), Judge())
    assert data["telemetry"]["cache_hits"] == 5
    assert len(engine.events) == data["renders"] - 5
    assert data["exports"]
    assert Journal(job).previous is None


def test_v3_unscorable_control_stops_before_block_search(options, tmp_path):
    job = v3_job(options, tmp_path)
    engine = Engine(job["lora"])
    scorer = Score("blocks")
    stats = dict(blocks={k: dict(norm=1.) for k in engine.primary_block_ids})
    def failed(image, scene):
        row = scorer(image, scene)
        if scene.get("reverse_of") == 2 and image.info["plain"]:
            row["similarity"] = None
        return row
    failed.views = scorer.views
    data = pp.optimize(engine, job, stats, lambda *args: None, None, failed, Judge())
    assert data["retries"] == [dict(scene=2, seed=7919)]
    assert data["renders"] == 10
    assert not data["trials"] and not data["exports"] and not data["probes"]
    assert "line 3, alternative without the trigger" in data["reason"]
    assert "107919" in pp.report_html(data)
