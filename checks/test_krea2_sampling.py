"""Krea 2 training targets and preview geometry, without downloading weights."""
from types import SimpleNamespace

import pytest
import torch

from fizgig.krea2 import sampling
from fizgig.krea2.driver import Krea2Driver


@pytest.mark.parametrize("channels", [1, 16])
def test_patch_order(channels):
    x = torch.arange(2 * channels * 6 * 10).reshape(2, channels, 6, 10)
    expected = x.reshape(2, channels, 3, 2, 5, 2).permute(0, 2, 4, 1, 3, 5).reshape(2, 15, -1)
    assert torch.equal(sampling.patch_tokens(x, 2), expected)


class Probe(torch.nn.Module):
    attn_mode = "sdpa"
    config = SimpleNamespace(patch=2)

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, img, context, t, pos, mask):
        self.calls.append((img, pos, mask))
        return torch.zeros_like(img)


@pytest.mark.parametrize("negative_len", [3, 9])
def test_guided_preview_matches_seed_travel(monkeypatch, negative_len):
    from fizgig.krea2 import attention
    monkeypatch.setattr(attention, "_TRIM_MULTIPLE", 1)
    driver, probe = Krea2Driver(), Probe()

    def cond(n):
        return {"hidden_states": torch.ones(n, 1, 2), "attention_mask": torch.ones(n, dtype=torch.bool)}

    noise = driver.initial_noise(42, 47, 64)
    opts = dict(steps=1, seed=42, cfg=3, neg_cond=cond(negative_len))
    result = driver.generate(probe, cond(3), 47, 64, **opts)
    assert torch.equal(result.float().cpu().squeeze(2), noise)
    assert torch.equal(result, driver.generate(probe, cond(3), 47, 64, noise=noise, **opts))
    for (img, pos, mask), n in zip(probe.calls[:2], (3, negative_len)):
        expected = sampling.prepare(noise.to(img), n, 2, torch.ones(1, n, dtype=torch.bool, device=img.device))
        assert all(torch.equal(a, b) for a, b in zip((img, pos, mask), expected))
    with pytest.raises(ValueError, match="Krea 2 noise shape"):
        driver.generate(probe, cond(3), 47, 64, noise=noise.transpose(-1, -2), **opts)


def test_cancel_after_last_step_skips_decode():
    abort = iter([False, True])
    with pytest.raises(sampling.SampleAborted):
        sampling.sample(Probe(), SimpleNamespace(temperal_downsample=[True] * 3, z_dim=16),
                        torch.ones(1, 3, 1, 2), torch.ones(1, 3, dtype=torch.bool),
                        device="cpu", width=32, height=32, steps=1, should_abort=lambda: next(abort))


def test_masked_loss_and_gradient_match_full_patchification(monkeypatch):
    driver = Krea2Driver()
    generator = torch.Generator().manual_seed(22)
    latent, noise, ref = torch.randn(3, 1, 16, 8, 12, generator=generator)
    mask = torch.rand(1, 1, 8, 12, generator=generator)
    scale = torch.tensor(0.25, requires_grad=True)

    def forward(dit, x, t, cond, keep):
        return sampling.patchify_block(x, 2)[0].float() * scale

    monkeypatch.setattr(driver, "_forward", forward)

    def run():
        loss = driver.loss_at(Probe(), latent, noise, torch.tensor([0.4]), {},
                              diff_ref=ref, diff_weight=0.5, loss_mask=mask)
        return loss.detach(), torch.autograd.grad(loss, scale)[0]

    actual = run()

    def reference(x, patch):
        b, c, h, w = x.shape
        return x.reshape(b, c, h // patch, patch, w // patch, patch).permute(
            0, 2, 4, 1, 3, 5).reshape(b, -1, c * patch * patch)

    monkeypatch.setattr(sampling, "patch_tokens", reference)
    assert all(torch.equal(a, b) for a, b in zip(actual, run()))
