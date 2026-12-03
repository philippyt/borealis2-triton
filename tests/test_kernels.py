from __future__ import annotations

import torch

from borealis.kernels.attention import (
    build_topk_block_mask,
    prism_spectral_scores,
    triton_block_sparse_attention,
    triton_sliding_window_attention,
)
from borealis.kernels.moe_fp8 import quantize_fp8_per_row
from borealis.kernels.moe_nf4 import NF4Experts, pack_nf4_group64


def test_prism_and_block_sparse_cpu_fallback() -> None:
    q = torch.randn((1, 4, 128, 64))
    k = torch.randn((1, 2, 128, 64))
    v = torch.randn((1, 2, 128, 64))
    scores = prism_spectral_scores(q, k, block_size=64, scale=0.125, low_freq_frac=0.75)
    assert tuple(scores.shape) == (1, 2, 2)
    mask = build_topk_block_mask(scores, sparsity=0.5)
    out = triton_block_sparse_attention(q, k, v, mask, scale=0.125, block_size=64)
    assert out.shape == q.shape and torch.isfinite(out).all()


def test_sliding_window_cpu_fallback() -> None:
    q = torch.randn((1, 4, 128, 64))
    k = torch.randn((1, 2, 128, 64))
    v = torch.randn((1, 2, 128, 64))
    out = triton_sliding_window_attention(q, k, v, window=64, scale=0.125)
    assert out.shape == q.shape and torch.isfinite(out).all()


def test_fp8_and_nf4_quantization_roundtrip() -> None:
    w = torch.randn((2, 32, 128), dtype=torch.float32) * 0.1

    wq, sc = quantize_fp8_per_row(w)
    w_fp8_rec = wq.float() * sc.float().unsqueeze(-1)
    assert float((w - w_fp8_rec).abs().mean() / w.abs().mean()) < 0.04

    mod = NF4Experts.from_empty(num_experts=2, hidden_size=128, intermediate_size=64, has_awq=True, device="cpu")
    p, s = pack_nf4_group64(w)
    w_nf4_rec = mod._deq_expert(p[0], s[0], torch.float32)
    assert float((w[0] - w_nf4_rec).abs().mean() / w[0].abs().mean()) < 0.12
