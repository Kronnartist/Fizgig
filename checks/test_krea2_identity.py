"""No weights, user photos or CUDA needed for the Krea 2 identity and preview checks."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from fizgig.families.registry import get
from fizgig.krea2.identity import face_view, preview_inputs, tradeoff, view_scores
from fizgig.krea2.lab import Scorer, verdict


def point(epoch, face, clip, signature="a"):
    return dict(epoch=epoch, face=face, clip=clip, balance=face * .5 + clip, signature=signature)


def test_identity_priority_decline_and_flexibility_are_independent():
    rows = [point(3, .5, .4)] + [point(i, .56, .33) for i in (4, 5, 6)]
    result = verdict(rows, True)
    assert result["best"] == 4 and result["balanced"] == 3 and not result["declining"]
    assert tradeoff(rows)["baseline"] == 3 and tradeoff(rows)["current"] == 6
    assert not tradeoff(rows[:-1])
    assert not tradeoff(rows + [point(7, .61, .3, "b")])
    assert not tradeoff(rows + [{"epoch": 7, "signature": "a"}])
    assert verdict(rows + [point(7, .56, .39)], True)["best"] == 7
    falling = rows + [point(i, .49, .42) for i in (7, 8, 9)]
    assert verdict(falling, True)["declining"]
    assert not verdict(falling, False)["declining"]
    assert not verdict(falling[:-1] + [{"epoch": 9, "signature": "a"}], True)


def test_view_is_observed_and_robust_to_roll_scale_and_missing_eyes():
    assert face_view([(0, 0), (10, 0), (5, 6)]) == "front"
    assert face_view([(1, 2), (1, 22), (-11, 18)]) == "three-quarter"
    assert face_view([(0, 0), (10, 0), (-1, 6)]) == "profile"
    assert face_view([(0, 0)] * 3) == face_view(None) == "unknown"
    views = view_scores([dict(view="front", face=.4), dict(view="front", face=.6)])
    assert views == {"front": {"count": 2, "face": .5}}


def test_cpu_score_reuses_prompt_embeddings_and_rejects_ambiguous_faces(tmp_path):
    path = tmp_path / "photo.png"
    Image.new("RGB", (32, 32)).save(path)
    scorer = Scorer.__new__(Scorer)
    calls = []
    info = {"count": 1, "landmarks": [(0, 0), (10, 0), (5, 6)]}
    scorer.face = SimpleNamespace(embed_with_landmarks=lambda photo: (np.array([1., 0.]), info))
    scorer.references = [np.array([.7, .3])]
    scorer.preprocess = lambda p: torch.ones(2)
    scorer.tokenize = lambda p: p
    scorer.text_features = {}
    scorer.model = SimpleNamespace(encode_image=lambda x, normalize: torch.tensor([[.1, .5]]),
                                  encode_text=lambda x, normalize: calls.append(x) or torch.tensor([[1., 0.]]))
    for _ in range(2):
        score = scorer.measure([path], ["profile"])
        assert score["views"]["front"]["face"] == .7
        assert score["per_prompt"][0]["view"] == "front"
    assert calls == [["profile"]]
    info["count"] = 2
    with pytest.raises(ValueError, match="2 faces"):
        scorer.measure([path], ["portrait"])


def test_live_only_replaces_creative_prompts_and_their_seeds():
    original = ["a", "b", "c"], ["front", "profile", "city"], [77, 42, 1234]
    result = preview_inputs(["d", "e"], ["sea", "sky"], 19, 2, *original)
    assert result == (["a", "b", "d", "e"], ["front", "profile", "sea", "sky"], [77, 42, 19, 20])
    assert original[1][-1] == "city"
    assert preview_inputs(["z"], ["beach"], [99], 0, *original) == (["z"], ["beach"], [99])


def test_live_history_survives_continue_and_can_be_reverted(monkeypatch, tmp_path):
    from fizgig.web import history, server
    monkeypatch.setattr(history, "HISTORY_FILE", str(tmp_path / "runs.json"))
    monkeypatch.setattr(server, "STATE_FILE", str(tmp_path / "web_state.json"))
    launch = dict(SAMPLE_PROMPT="old", SAMPLE_SEED="22", LORA_NAME="test", KREA2_IDENTITY_PROMPTS="fixed")
    rid = history.start("web", "krea2", "test", str(tmp_path), "", launch)
    monkeypatch.setattr(server, "_run", dict(history_id=rid, family="krea2", values=dict(launch)))
    server.save_state({"last_run": dict(family="krea2", values=launch)})
    edit = dict(SAMPLE_SEED="77", SAMPLE_STEPS="8", KREA2_IDENTITY_PROMPTS="wrong", LEARNING_RATE="1")
    server._krea2_samples_locked(rid, edit, "{trigger} in sunlight")
    saved = history.get(rid)["values"]
    assert saved == server.load_state()["last_run"]["values"] == server._run["values"]
    assert saved == dict(launch, SAMPLE_PROMPT="{trigger} in sunlight", SAMPLE_SEED="77", SAMPLE_STEPS="8")
    server._krea2_samples_locked("stale-run", {}, "do not apply")
    assert history.get(rid)["values"] == saved
    server._krea2_samples_locked(rid, {}, "")
    assert history.get(rid)["values"] == launch == server.load_state()["last_run"]["values"]


@pytest.mark.parametrize("guided", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_preview_reuse_matches_uncached_and_expires_per_image(monkeypatch, guided, dtype):
    from fizgig.krea2 import driver as D
    from fizgig.krea2.model import SingleMMDiTConfig, SingleStreamDiT
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(D, "DTYPE", dtype)
    torch.manual_seed(123)
    model = SingleStreamDiT(SingleMMDiTConfig(features=64, tdim=32, txtdim=24, heads=4, multiplier=2,
                                             layers=1, patch=2, channels=16, txtlayers=3,
                                             txtheads=4, txtkvheads=2)).float().eval()
    driver = get("krea2").load_driver()

    def caption(n):
        return {"hidden_states": torch.randn(n, 3, 24), "attention_mask": torch.ones(n, dtype=torch.bool)}
    cond = caption(9)
    kwargs = dict(steps=3, seed=11, cfg=4.5 if guided else 1., neg_cond=caption(5))
    calls = []
    for module in (model.txtfusion, model.posemb):
        module.register_forward_hook(lambda m, args, y: calls.append(type(m).__name__))
    expected = driver.generate(model, cond, 64, 64, **kwargs)
    assert len(calls) == 6 * (2 if guided else 1)
    calls.clear()
    monkeypatch.setattr(driver, "_preview_cache_ok", lambda *args: True)
    actual = driver.generate(model, cond, 64, 64, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(calls) == 2 * (2 if guided else 1)
    again = driver.generate(model, caption(12), 64, 64, **kwargs)
    assert len(calls) == 4 * (2 if guided else 1)
    assert not torch.equal(again, actual)


def test_preview_memory_guard(monkeypatch):
    driver = get("krea2").load_driver()
    driver.compact_transfer = True
    model = SimpleNamespace(training=False, blocks_to_swap=0)
    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (2**30, 32 * 2**30))
    assert not driver._preview_cache_ok(model, device, 8)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (5 * 2**30, 32 * 2**30))
    assert driver._preview_cache_ok(model, device, 8)
    model.blocks_to_swap = 2
    assert not driver._preview_cache_ok(model, device, 8)
    model.blocks_to_swap = 0
    model.training = True
    assert not driver._preview_cache_ok(model, device, 8)
