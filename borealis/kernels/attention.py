from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def _pad_to_block(x: torch.Tensor, block_size: int) -> tuple[torch.Tensor, int]:
    seq_len = x.shape[-2]
    rem = seq_len % block_size
    if rem == 0:
        return x, seq_len // block_size
    pad = block_size - rem
    return F.pad(x, (0, 0, 0, pad)), (seq_len + pad) // block_size


def prism_spectral_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    block_size: int = 64,
    scale: float = 1.0,
    low_freq_frac: float = 0.75,
    sub_blocks: int = 4,
) -> torch.Tensor:
    """Compute causal Prism block-level attention scores [B, NB_q, NB_k]."""
    q_pad, nb_q = _pad_to_block(q.float(), block_size)
    k_pad, nb_k = _pad_to_block(k.float(), block_size)
    bsz, h_q, _, dim = q_pad.shape
    h_kv = k_pad.shape[1]

    # Gemma 4 half-rotated RoPE layout: early dims in each half are high-frequency, late dims are low-frequency/NoPE.
    half = dim // 2
    hi_end = int(half * (1.0 - low_freq_frac))
    hi_idx = list(range(0, hi_end)) + list(range(half, half + hi_end))
    lo_idx = list(range(hi_end, half)) + list(range(half + hi_end, dim))
    hi_t = torch.tensor(hi_idx, device=q.device, dtype=torch.long)
    lo_t = torch.tensor(lo_idx, device=q.device, dtype=torch.long)

    q_lo = q_pad.index_select(-1, lo_t).view(bsz, h_q, nb_q, block_size, -1).mean(dim=3)
    k_lo = (
        k_pad.index_select(-1, lo_t)
        .view(bsz, h_kv, nb_k, block_size, -1)
        .mean(dim=3)
        .repeat_interleave(h_q // h_kv, dim=1)
    )
    s_lo = torch.matmul(q_lo, k_lo.transpose(-2, -1)) * scale

    sub_sz = max(1, block_size // sub_blocks)
    q_hi = q_pad.index_select(-1, hi_t).view(bsz, h_q, nb_q, block_size, -1).mean(dim=3)
    k_hi_sub = (
        k_pad.index_select(-1, hi_t)
        .view(bsz, h_kv, nb_k, sub_blocks, sub_sz, -1)
        .mean(dim=4)
        .repeat_interleave(h_q // h_kv, dim=1)
    )
    s_hi = (torch.einsum("bhqd,bhksd->bhqks", q_hi, k_hi_sub) * scale).max(dim=-1).values

    e_lo = q_lo.pow(2).mean().sqrt().clamp_min(1e-6)
    e_hi = q_hi.pow(2).mean().sqrt().clamp_min(1e-6)
    w_hi = (e_hi / (e_lo + e_hi)).item()
    scores = ((1.0 - w_hi) * s_lo + w_hi * s_hi).mean(dim=1)

    if nb_q == nb_k:
        causal = torch.tril(torch.ones((nb_q, nb_k), dtype=torch.bool, device=q.device))
        return scores.masked_fill(~causal, float("-inf"))
    return scores


def build_topk_block_mask(
    scores: torch.Tensor,
    sparsity: float,
    keep_bos_blocks: int = 1,
    keep_local_blocks: int = 2,
) -> torch.Tensor:
    """Convert causal block scores [B, NB, NB] into a uint8 mask [B, 1, NB, NB]."""
    bsz, nb, _ = scores.shape
    mask = torch.zeros((bsz, 1, nb, nb), dtype=torch.uint8, device=scores.device)
    for qb in range(nb):
        avail = qb + 1
        k_budget = min(avail, max(keep_bos_blocks + keep_local_blocks, int(math.ceil(avail * (1.0 - sparsity)))))
        mask[:, 0, qb, : min(keep_bos_blocks, avail)] = 1
        mask[:, 0, qb, max(0, qb - keep_local_blocks + 1) : qb + 1] = 1
        rem = k_budget - int(mask[0, 0, qb, :avail].sum().item())
        if rem > 0:
            row = scores[:, qb, :avail].clone().masked_fill(mask[:, 0, qb, :avail].bool(), float("-inf"))
            topk_idx = torch.topk(row, k=min(rem, avail), dim=-1).indices
            mask[:, 0, qb].scatter_(1, topk_idx, 1)
    return mask


if HAS_TRITON:

    @triton.jit
    def _block_sparse_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, Mask_ptr, Out_ptr,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_mb, stride_mh, stride_mq, stride_mk,
        stride_ob, stride_oh, stride_ot, stride_od,
        T, NB_K, scale,
        H_Q: tl.constexpr, H_KV: tl.constexpr, H_M: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        h_q = pid_bh % H_Q
        h_kv = h_q // (H_Q // H_KV)
        h_m = h_q if H_M == H_Q else 0

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < T

        q = tl.load(Q_ptr + b * stride_qb + h_q * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        max_k_block = tl.minimum(pid_m + 1, NB_K)
        mask_row_base = Mask_ptr + b * stride_mb + h_m * stride_mh + pid_m * stride_mq

        for kb in range(0, max_k_block):
            if tl.load(mask_row_base + kb * stride_mk) != 0:
                offs_n = kb * BLOCK_N + tl.arange(0, BLOCK_N)
                mask_n = offs_n < T
                k = tl.load(K_ptr + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
                qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
                valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] >= offs_n[None, :])
                qk = tl.where(valid, qk, -float("inf"))

                m_new = tl.maximum(m_i, tl.max(qk, axis=1))
                alpha = tl.exp(m_i - m_new)
                p = tl.where(valid, tl.exp(qk - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]

                v = tl.load(V_ptr + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)
                acc += tl.dot(p.to(v.dtype), v).to(tl.float32)
                m_i = m_new

        out = acc / tl.maximum(l_i[:, None], 1e-12)
        tl.store(Out_ptr + b * stride_ob + h_q * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od, out.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit
    def _sliding_window_gqa_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, Out_ptr,
        stride_qb, stride_qh, stride_qt, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_ob, stride_oh, stride_ot, stride_od,
        T, scale,
        WINDOW: tl.constexpr, H_Q: tl.constexpr, H_KV: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        hkv = hq // (H_Q // H_KV)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < T

        q = tl.load(Q_ptr + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        kb_start = tl.maximum(0, pid_m * BLOCK_M - WINDOW + 1) // BLOCK_N
        kb_end = tl.minimum(pid_m + 1, tl.cdiv(T, BLOCK_N))

        m_i = tl.full([BLOCK_M], -1e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for kb in range(kb_start, kb_end):
            offs_n = kb * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            k = tl.load(K_ptr + b * stride_kb + hkv * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
            diff = offs_m[:, None] - offs_n[None, :]
            valid = (diff >= 0) & (diff < WINDOW) & mask_n[None, :]
            qk = tl.where(valid, qk, -1e30)

            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            v = tl.load(V_ptr + b * stride_vb + hkv * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        out = (acc / tl.maximum(l_i[:, None], 1e-12)).to(Out_ptr.dtype.element_ty)
        tl.store(Out_ptr + b * stride_ob + hq * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od, out, mask=mask_m[:, None])


def triton_block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask: torch.Tensor,
    scale: float = 1.0,
    block_size: int = 64,
) -> torch.Tensor:
    """Compute causal block-sparse FlashAttention over [B, H_q, T, D] inputs."""
    bsz, h_q, seq_len, dim = q.shape
    h_kv = k.shape[1]
    h_m = block_mask.shape[1]
    nb_q = (seq_len + block_size - 1) // block_size
    nb_k = block_mask.shape[3]

    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    m_c = block_mask.to(dtype=torch.uint8).contiguous()

    if not HAS_TRITON or not q.is_cuda:
        k_exp = k_c.repeat_interleave(h_q // h_kv, dim=1)
        v_exp = v_c.repeat_interleave(h_q // h_kv, dim=1)
        m_exp = m_c.repeat_interleave(h_q // h_m, dim=1) if h_m == 1 else m_c
        tok_mask = m_exp.repeat_interleave(block_size, dim=2).repeat_interleave(block_size, dim=3)[:, :, :seq_len, :seq_len].bool()
        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=q.device))
        scores = ((q_c.float() @ k_exp.float().transpose(-2, -1)) * scale).masked_fill(~(tok_mask & causal), float("-inf"))
        probs = torch.nan_to_num(F.softmax(scores, dim=-1), 0.0)
        return (probs @ v_exp.float()).to(q.dtype)

    out = torch.empty_like(q_c)
    _block_sparse_fwd_kernel[(nb_q, bsz * h_q)](
        q_c, k_c, v_c, m_c, out,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        k_c.stride(0), k_c.stride(1), k_c.stride(2), k_c.stride(3),
        v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
        m_c.stride(0), m_c.stride(1), m_c.stride(2), m_c.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        seq_len, nb_k, float(scale),
        H_Q=h_q, H_KV=h_kv, H_M=h_m,
        BLOCK_M=block_size, BLOCK_N=block_size, HEAD_DIM=dim,
        num_warps=4, num_stages=2,
    )
    return out


def triton_sliding_window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window: int = 1024,
    scale: float = 1.0,
) -> torch.Tensor:
    """Compute O(T * window) causal sliding-window GQA over [B, H_q, T, D] inputs."""
    bsz, h_q, seq_len, dim = q.shape
    h_kv = k.shape[1]
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()

    if not HAS_TRITON or not q.is_cuda:
        idx = torch.arange(seq_len, device=q.device)
        diff = idx[:, None] - idx[None, :]
        mask = (diff >= 0) & (diff < window)
        k_exp = k_c.repeat_interleave(h_q // h_kv, dim=1)
        v_exp = v_c.repeat_interleave(h_q // h_kv, dim=1)
        return F.scaled_dot_product_attention(q_c, k_exp, v_exp, attn_mask=mask.view(1, 1, seq_len, seq_len), scale=scale)

    out = torch.empty_like(q_c)
    _sliding_window_gqa_fwd_kernel[(triton.cdiv(seq_len, 64), bsz * h_q)](
        q_c, k_c, v_c, out,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        k_c.stride(0), k_c.stride(1), k_c.stride(2), k_c.stride(3),
        v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        seq_len, float(scale),
        WINDOW=window, H_Q=h_q, H_KV=h_kv,
        BLOCK_M=64, BLOCK_N=64, HEAD_DIM=dim,
        num_warps=4, num_stages=2,
    )
    return out
