"""Automatic Krea 2 profiling, without a GPU, downloads or photos of people."""
import json
from pathlib import Path
import threading
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image
import pytest
import torch
from safetensors.torch import save_file

from fizgig.krea2 import auto_profile as auto
from fizgig.web import auto_profile as select


@pytest.fixture
def run(tmp_path):
    rec = dict(id="abc", family="krea2", lora="Sample", output_dir=str(tmp_path),
               image_folder=str(tmp_path), result="finished")
    refs = ["a.png", "b.png", "c.png"]
    for n in refs:
        Image.new("RGB", (32, 32), "white").save(tmp_path / n)
    rows = []
    for epoch, score in enumerate((.99, .55, .6), 1):
        save_file({"a": torch.ones(1)}, str(tmp_path / f"Sample-{epoch:06d}.safetensors"),
                  metadata={"modelspec.trigger_phrase": "alice"})
        rows.append(dict(epoch=epoch, signature="old" if epoch == 1 else "current",
                         modes=dict(turbo=dict(face=score, clip=.4)), recipe=dict(prompts=["a woman"])))
    data = dict(name="Sample", checks=rows, references=refs, calibration=dict(status="complete", completed=[2, 3]),
                calibrated=dict(turbo=dict(epoch=2, strength=1.2)))
    report = tmp_path / "krea2_lab/Sample/report.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(data))
    return rec


def test_v4_compares_only_valid_saved_epochs(run, tmp_path):
    job = select.prepare(run, compare=True)
    assert [(c["epoch"], c["strength"]) for c in job["checkpoints"]] == [(2, 1.2), (3, 1.)]
    select.configure(job, dict(version=4, kind="person"))
    assert len(job["auto"]["screen_scenes"]) == 4
    (tmp_path / "Sample-000003.safetensors").unlink()
    with pytest.raises(ValueError, match="two or more"):
        select.prepare(run, compare=True)


def test_selection(run, tmp_path):
    job = select.prepare(run)
    assert job["auto"]["strength"] == 1.2 and job["auto"]["epoch"] == 2
    assert job["prompt"] == "alice, " + job["class_prompt"]
    assert "woman" in job["prompt"] and len(job["baselines"]) == 3
    assert len(select.sources([run, dict(run, id="earlier")])) == 1
    early = dict(run, result="running", lora="New", values={"KREA2_CALIBRATE": True})
    assert "note" in select.sources([early])[0]
    assert "note" in select.sources([dict(run, result="running")])[0]
    (tmp_path / "Sample-000002.safetensors").unlink()
    assert select.prepare(run)["auto"]["epoch"] == 3
    assert select.prepare(run)["auto"]["strength"] == 1.
    (tmp_path / "c.png").unlink()
    assert "missing" in select.sources([run])[0]["error"]
    (tmp_path / "Sample-000003.safetensors").unlink()
    with pytest.raises(ValueError, match="latest recipe"):
        select.prepare(run)
    with pytest.raises(ValueError):
        select.prepare(dict(run, lora="../other"))
    with pytest.raises(ValueError):
        select.prepare(run, 2048)


def test_validation():
    baseline = [[.60, .30], [.60, .30]]
    for v in ([], [[.65, .3]], [[.65, .3], [None, .3]], [[.61, float("nan")]] * 2,
              [[.68, .31]] * 2, [[.603, .299]] * 2, [[.70, .2], [.59, .2]], [[.64, .34], [.7, .20]]):
        assert not auto.compare(baseline, v)["pass"]
    good = auto.compare(baseline, [[.64, .28]] * 2)
    assert good["pass"]
    assert auto.winners([{"id": 1, "validation": good}]) == {1: ["Identity_Max", "Balanced", "Low_Bleed"]}
    assert auto.winners([{"id": 1, "validation": auto.compare(baseline, baseline)}]) == {}


class Faces:
    label = "Fake"

    def embed_with_landmarks(self, image):
        x = min(1., image.getpixel((0, 0))[0] / 200)
        return np.array([x, np.sqrt(1 - x*x)]), {"count": 1}


class Engine:
    primary_block_ids = {"a", "b"}

    def __init__(self, source, broken):
        self.source = source
        self.net = self
        self.broken = broken
        self.weights = {}
        self.swaps = []
        self.enabled = True

    def block_groups(self):
        return [NS(label=b, blocks=[NS(id=b, label=b)]) for b in ("a", "b")]

    def default_state(self, w, h):
        return NS(blocks={b: NS(primary_enabled=True, primary_strength=1.) for b in self.primary_block_ids})

    def encode(self, prompts, size):
        assert len(set(prompts)) == 6

    def set_enabled(self, role, value):
        self.enabled = value

    def set_outside(self, role, value):
        pass

    def apply_state(self, state):
        pass

    def generate_preview(self, state, seed, prompt, width, height):
        assert state.primary_scale == 1.2 and width == height == 768
        a, b = (self.enabled * bs.primary_enabled * bs.primary_strength * self.weights.get(k, 1.)
                for k in ("a", "b") for bs in [state.blocks[k]])
        value = 40 + 75*a - 15*b if prompt.startswith("alice,") else 20 + 45*b
        return Image.new("RGB", (32, 32), (round(value), 0, 0))

    def save_repaired(self, path, state, include_donor):
        sliders = {k: b.primary_strength for k, b in state.blocks.items() if b.primary_strength != 1.}
        assert not include_donor and Path(path).suffix == ".pending"
        Path(path).write_text(json.dumps({"a": .5} if self.broken else sliders))
        return dict(dropped_blocks=[], rescaled_blocks=list(sliders), use_at=state.primary_scale)

    def swap_primary_weights(self, path):
        self.swaps.append(path)
        self.weights = {} if path == self.source else json.loads(Path(path).read_text())
        return True


@pytest.mark.parametrize("broken", [False, True])
def test_baked_file_decides(run, tmp_path, monkeypatch, broken):
    from fizgig import face_utils
    from fizgig.families.block_profile import write_report
    from fizgig.families.registry import get
    monkeypatch.setattr(face_utils, "FaceEmbedder", lambda name: Faces())
    job = dict(select.prepare(run), plan={"dit_path": "test.safetensors"})
    source = Path(job["lora"])
    before = source.read_bytes()
    engine = Engine(str(source), broken)
    page = tmp_path / "report.html"
    live = auto.LiveReport(page, job)
    steps = []
    abl, result = auto.optimize(engine, job, lambda d, n, t: steps.append((d, n)), live.preview)
    assert steps[-1] == (result["renders"], result["renders"])
    live.update("Testing <mix>", *steps[-1])
    assert "Testing &lt;mix&gt;" in page.read_text("utf8") and len(live.previews) == 6
    assert len(engine.swaps) == 4 and engine.swaps[-1] == str(source) and source.read_bytes() == before
    assert bool(result["exports"]) != broken
    assert len(list((tmp_path / "AutoProfiler").rglob("*.safetensors"))) == len(result["exports"])
    assert not list((tmp_path / "AutoProfiler").rglob("*.pending"))
    assert len(result["original"]) == 4
    stats = dict(rank_for={.9: 2, .95: 2, .99: 2}, max_rank=2, modules=2,
                 blocks={'a': dict(norm=1., retained={2: 1.})}, retained={2: 1.})
    _, side = write_report(get("krea2"), str(source), stats, abl, str(page), {}, auto=result)
    assert "Fresh seed comparisons" in page.read_text("utf8")
    record = json.loads(Path(side).read_text("utf8"))["auto_profile"]
    assert "thumbs" not in record and record["exports"] == result["exports"]


def test_queue_cancel(monkeypatch):
    from fizgig.web import tools
    monkeypatch.setattr(tools, "_J", {"profile": tools._job()})
    pending = threading.Event()

    def dispatch(ticket):
        pending.set()
        return "Waiting for training."

    tools.queue_profile("sample", dispatch)
    assert pending.wait(5) and not tools.holding_gpu()
    assert tools.status("profile")["state"] == "waiting"
    with pytest.raises(ValueError):
        tools.queue_profile("second", dispatch)
    assert tools.stop("profile") and tools.status("profile")["state"] == "stopped"


def test_queue_rechecks_run(run, monkeypatch):
    from fizgig.web import server, tools
    run.update(result="running")
    monkeypatch.setattr(server.history, "runs", lambda: [run])
    monkeypatch.setitem(server._run, "history_id", run["id"])
    pending, jobs = [], []
    monkeypatch.setattr(tools, "queue_profile", lambda name, fn: pending.append(fn))
    monkeypatch.setattr(tools, "run_profile", lambda j, ticket: jobs.append(j))
    monkeypatch.setattr(server, "_studio_queue_busy", lambda: "")
    monkeypatch.setattr(server, "_studio_samples", lambda d: {})
    monkeypatch.setattr(server, "load_prefs", lambda: {})
    monkeypatch.setattr(server.studio, "plan", lambda *a, **kw: (dict(use_checkpoint_sampling=True), None, "", []))
    monkeypatch.setattr(server.studio, "generating", lambda: False)
    monkeypatch.setattr(server.studio, "stop_worker", lambda: None)
    monkeypatch.setattr(server.captions, "unload", lambda: None)
    server._auto_profile("abc", 768)
    ticket = threading.Event()
    assert "training" in pending[0](ticket)
    run.update(result="stopped")
    with pytest.raises(ValueError, match="did not finish"):
        pending[0](ticket)
    assert not jobs
    run.update(result="finished")
    pending[0](ticket)
    assert len(jobs) == 1 and jobs[0]["auto"]["strength"] == 1.2
    monkeypatch.setattr(server.history, "runs", lambda: [dict(run, id="new"), run])
    with pytest.raises(ValueError, match="Another run"):
        server._auto_profile("abc", 768)



def test_worker_staging_cleanup(run, monkeypatch):
    from fizgig.web import tools
    launched = {}

    def start(kind, cmd, first_line, **kw):
        launched.update(kw, path=Path(cmd[-1]))

    monkeypatch.setattr(tools, "_start", start)
    tools.run_profile(select.prepare(run))
    path = launched["path"]
    staging = Path(json.loads(path.read_text())["scratch"])
    assert staging.parent == Path(run["output_dir"]) and staging == path.parent
    (staging / "mix-1.pending").touch()
    launched["cleanup"]()
    assert not staging.exists() and Path(run["output_dir"]).is_dir()


def test_live_progress(monkeypatch):
    from fizgig.web import tools
    monkeypatch.setattr(tools, "_J", {"profile": tools._job()})
    tools._line("profile", '@@P {"live_report": "x.html"}')
    tools._line("profile", '@@P {"done": 2, "total": 82, "text": "Testing"}')
    state = tools.status("profile")
    assert state["output"] == "x.html" and state["progress"] == [2, 82]



@pytest.mark.parametrize("fail_all", [False, True])
def test_only_missing_original_gets_fixed_retry(run, monkeypatch, fail_all):
    from fizgig import face_utils
    monkeypatch.setattr(face_utils, "FaceEmbedder", lambda name: Faces())
    job = dict(select.prepare(run), plan={"dit_path": "test.safetensors"})
    engine = Engine(job["lora"], False)
    original_render = auto._render_pair
    seen = []

    def pair(eng, state, trigger, text, seed, *args, **kwargs):
        scored = original_render(eng, state, trigger, text, seed, *args, **kwargs)
        seen.append((text, seed))
        if text == job["auto"]["controls"][2] and (seed == 9012 or (fail_all and seed != 5678)):
            return [None, None]
        return scored

    monkeypatch.setattr(auto, "_render_pair", pair)
    _, result = auto.optimize(engine, job, lambda d, n, t: None)
    assert result["renders"] <= 12 + 10 + 32
    assert result["retries"][0] == dict(pair=3, previous=9012, replacement=3459)
    assert result["pair_seeds"][:3] == [5678, 9012, 5678]
    if fail_all:
        assert not engine.swaps and not result["exports"]
        assert len(result["retries"]) == 2
    else:
        assert len(engine.swaps) == 3
        assert sum(seed == 3459 for _, seed in seen) == 3
        assert sum(seed == 9012 and text == job["auto"]["controls"][2] for text, seed in seen) == 1
        assert "Seed 3459" in auto.report_html(result)


@pytest.mark.parametrize("resume", ["", "saved-state"])
def test_start_to_overnight_profile(run, monkeypatch, resume):
    """Real server start, queued wait and dispatch. Simulate training and the two worker boundaries."""
    from fizgig.web import helpers, server, tools
    run.update(result="running", values={"KREA2_OVERNIGHT": True})
    pending, jobs, launched = [], [], []
    monkeypatch.setattr(server, "_run", dict(proc=None, state="idle"))
    monkeypatch.setattr(server, "_startup", {"offer": False})
    monkeypatch.setattr(server, "_rebuilding_cache", lambda plan: True)
    monkeypatch.setattr(server, "_plan", lambda *args: (
        None, dict(LORA_NAME=run["lora"], LORA_OUTPUT_DIR=run["output_dir"], krea2_lab=["smart"]),
        NS(problems=[], files=[], dirs=[], console=[], stages=[NS(name="Training", cmd=["train"])])))
    monkeypatch.setattr(server.history, "start", lambda *a, **kw: run["id"])
    monkeypatch.setattr(server.history, "runs", lambda: [run])
    monkeypatch.setattr(server, "load_state", lambda: {})
    monkeypatch.setattr(server, "load_prefs", lambda: {})
    for obj, key in ((server, "save_state"), (server, "set_folder_lora_name"), (server, "append_log"),
                     (server, "_open_run_log"), (server.studio_queue, "pause"), (server.captions, "unload"),
                     (server.studio, "stop_worker"), (helpers, "share_stop_all"), (helpers, "share_cache_plan")):
        monkeypatch.setattr(obj, key, lambda *a, **kw: None)
    monkeypatch.setattr(server.studio, "generating", lambda: False)
    monkeypatch.setattr(server.studio, "holding_gpu", lambda: False)
    monkeypatch.setattr(server.studio, "status", lambda: {})
    monkeypatch.setattr(server.captions, "status", lambda: {"state": "idle"})
    monkeypatch.setattr(server, "_studio_samples", lambda d: {})
    monkeypatch.setattr(server.studio, "plan", lambda *a, **kw: (dict(use_checkpoint_sampling=True), None, "", []))
    monkeypatch.setattr(server, "_studio_queue_busy", lambda: "")
    monkeypatch.setattr(tools, "queue_profile", lambda name, fn, enqueue: pending.append((fn, enqueue)))
    monkeypatch.setattr(tools, "run_profile", lambda j, ticket: jobs.append(j))
    monkeypatch.setattr(server, "_run_stages", lambda *args: launched.append(args))
    result = server._start_one("krea2", run["values"], run["image_folder"], resume, None, "", None, "")
    assert result["ok"] and len(pending) == 1 and pending[0][1] is True
    ticket = threading.Event()
    dispatch = pending[0][0]
    assert "training" in dispatch(ticket)
    assert not jobs
    run.update(result="paused")
    with pytest.raises(ValueError, match="did not finish"):
        dispatch(ticket)
    run.update(result="finished")
    dispatch(ticket)
    assert len(jobs) == 1
    job = jobs[0]
    assert job["size"] == 768 and job["auto"]["depth"] == "deep"
    assert job["auto"]["version"] == 3 and job["auto"]["two_way"] and job["auto"]["vision"]
    assert len(job["auto"]["scenes"]) == 16 and job["auto"]["audit_start"] == 10
    assert job["auto"]["epoch"] == 2 and job["auto"]["strength"] == 1.2
