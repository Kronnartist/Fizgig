"""Time Krea 2 caption transfers and one frozen RAW transformer block with synthetic inputs."""
import argparse
import statistics
import time

import torch
from safetensors import safe_open

from fizgig.krea2.driver import Krea2Driver
from fizgig.krea2.model import SingleStreamBlock, PositionalEncoding, AttentionParams


def milliseconds(fn, repeats):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000 / repeats)
    return round(statistics.median(samples), 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", help="Krea 2 RAW bf16 safetensors")
    args = parser.parse_args()
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), torch.__version__)
    driver = Krea2Driver()
    h = torch.randn((1, 512, 12, 2560), dtype=torch.bfloat16)
    mask = torch.zeros((1, 512), dtype=torch.bool)
    mask[:, :76] = mask[:, -4:] = True
    batch = {"cond__hidden_states": h, "cond__attention_mask": mask}

    def transfer():
        return driver.batch_cond(batch, "cuda")

    reference = driver._text(transfer(), "cuda")
    baseline = milliseconds(transfer, 20)
    driver.compact_transfer = True
    actual = driver._text(transfer(), "cuda")
    assert all(torch.equal(a, b) for a, b in zip(reference, actual))
    print("Caption transfer (ms), full vs compact:", baseline, milliseconds(transfer, 20))
    with torch.device("meta"):
        block = SingleStreamBlock(6144, 48, 4, kvheads=12)
    with safe_open(args.raw, framework="pt", device="cpu") as f:
        block.load_state_dict({k: f.get_tensor("blocks.0." + k) for k in block.state_dict()}, assign=True)
    block.requires_grad_(False).to("cuda", torch.bfloat16)
    for tokens in (1024, 4096):
        n = tokens + 256
        x = torch.randn(1, n, 6144, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        t = torch.randn(1, 1, 6 * 6144, device="cuda", dtype=x.dtype)
        pos = torch.zeros(1, n, 3, device="cuda")
        pos[:, :tokens, 1] = torch.arange(tokens, device="cuda") // int(tokens**0.5)
        pos[:, :tokens, 2] = torch.arange(tokens, device="cuda") % int(tokens**0.5)
        freqs = PositionalEncoding(6144, [32, 48, 48])(pos)
        valid = torch.arange(256, device="cuda")[None, :] < 80
        params = AttentionParams.create_attention_params_from_mask("torch", False, tokens, valid)

        def step():
            x.grad = None
            out = block(x, t, freqs, params)
            out[:, :tokens].float().square().mean().backward()

        torch.cuda.reset_peak_memory_stats()
        print(tokens, "image tokens, block 0 forward + input gradient (ms):", milliseconds(step, 8),
              "peak allocated GiB:", round(torch.cuda.max_memory_allocated() / 2**30, 2))
        assert torch.isfinite(x.grad).all()


if __name__ == "__main__":
    main()
