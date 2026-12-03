from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def quantize_fp8_per_row(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [E, N, K] weights to float8_e4m3fn with FP16 per-row scales."""
    wf = w.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0).to(torch.float16)
    wq = (wf / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return wq, scale.squeeze(-1).contiguous()


if HAS_TRITON:

    @triton.jit
    def _fp8_gate_up_gelu_kernel(
        X_ptr, W_ptr, S_ptr, TopKIdx_ptr, Inter_ptr,
        stride_we, stride_wn, stride_wh,
        stride_se, stride_sn,
        stride_ik, stride_ii,
        H: tl.constexpr, I: tl.constexpr,
        BLOCK_I: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        k_slot = tl.program_id(1)
        expert_id = tl.load(TopKIdx_ptr + k_slot)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < I

        sg = tl.load(S_ptr + expert_id * stride_se + offs_i * stride_sn, mask=mask_i, other=1.0).to(tl.float32)
        su = tl.load(S_ptr + expert_id * stride_se + (I + offs_i) * stride_sn, mask=mask_i, other=1.0).to(tl.float32)

        gate_acc = tl.zeros([BLOCK_I], dtype=tl.float32)
        up_acc = tl.zeros([BLOCK_I], dtype=tl.float32)
        w_base = W_ptr + expert_id * stride_we

        for h0 in range(0, H, BLOCK_H):
            offs_h = h0 + tl.arange(0, BLOCK_H)
            mask_h = offs_h < H
            x_vec = tl.load(X_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            wg = tl.load(w_base + offs_i[:, None] * stride_wn + offs_h[None, :] * stride_wh, mask=mask_i[:, None] & mask_h[None, :], other=0.0).to(tl.float32)
            wu = tl.load(w_base + (I + offs_i[:, None]) * stride_wn + offs_h[None, :] * stride_wh, mask=mask_i[:, None] & mask_h[None, :], other=0.0).to(tl.float32)
            gate_acc += tl.sum(wg * x_vec[None, :], axis=1)
            up_acc += tl.sum(wu * x_vec[None, :], axis=1)

        gate_acc *= sg
        up_acc *= su
        z = 0.7978845608028654 * (gate_acc + 0.044715 * gate_acc * gate_acc * gate_acc)
        e2z = tl.exp(tl.minimum(tl.maximum(2.0 * z, -40.0), 40.0))
        gelu_gate = 0.5 * gate_acc * (1.0 + (e2z - 1.0) / (e2z + 1.0))
        tl.store(Inter_ptr + k_slot * stride_ik + offs_i * stride_ii, (gelu_gate * up_acc).to(Inter_ptr.dtype.element_ty), mask=mask_i)

    @triton.jit
    def _fp8_down_reduce_kernel(
        Inter_ptr, W_ptr, S_ptr, TopKIdx_ptr, TopKW_ptr, Out_ptr,
        stride_ik, stride_ii,
        stride_we, stride_wh, stride_wi,
        stride_se, stride_sh,
        H: tl.constexpr, I: tl.constexpr, TOP_K: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_I: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        out_acc = tl.zeros([BLOCK_H], dtype=tl.float32)

        for k_slot in tl.static_range(0, TOP_K):
            expert_id = tl.load(TopKIdx_ptr + k_slot)
            w_slot = tl.load(TopKW_ptr + k_slot).to(tl.float32)
            sd = tl.load(S_ptr + expert_id * stride_se + offs_h * stride_sh, mask=mask_h, other=1.0).to(tl.float32)
            w_base = W_ptr + expert_id * stride_we
            k_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for i0 in range(0, I, BLOCK_I):
                offs_i = i0 + tl.arange(0, BLOCK_I)
                mask_i = offs_i < I
                inter_vec = tl.load(Inter_ptr + k_slot * stride_ik + offs_i * stride_ii, mask=mask_i, other=0.0).to(tl.float32)
                wd = tl.load(w_base + offs_h[:, None] * stride_wh + offs_i[None, :] * stride_wi, mask=mask_h[:, None] & mask_i[None, :], other=0.0).to(tl.float32)
                k_acc += tl.sum(wd * inter_vec[None, :], axis=1)
            out_acc += (k_acc * sd) * w_slot

        tl.store(Out_ptr + offs_h, out_acc.to(Out_ptr.dtype.element_ty), mask=mask_h)


def triton_moe_fp8_decode(
    hidden_states: torch.Tensor,
    w_gu_fp8: torch.Tensor,
    s_gu: torch.Tensor,
    w_dn_fp8: torch.Tensor,
    s_dn: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync fused FP8 MoE decode for T=1 tokens."""
    x = hidden_states.reshape(-1)
    idx = top_k_index.reshape(-1)
    wts = top_k_weights.reshape(-1)
    h_dim = int(x.shape[0])
    i_dim = int(w_dn_fp8.shape[2])
    top_k = int(idx.shape[0])

    inter = torch.empty((top_k, i_dim), device=x.device, dtype=x.dtype)
    out = torch.empty((h_dim,), device=x.device, dtype=x.dtype)
    _fp8_gate_up_gelu_kernel[(triton.cdiv(i_dim, 32), top_k)](
        x, w_gu_fp8, s_gu, idx, inter,
        w_gu_fp8.stride(0), w_gu_fp8.stride(1), w_gu_fp8.stride(2),
        s_gu.stride(0), s_gu.stride(1),
        inter.stride(0), inter.stride(1),
        H=h_dim, I=i_dim, BLOCK_I=32, BLOCK_H=128, num_warps=4,
    )
    _fp8_down_reduce_kernel[(triton.cdiv(h_dim, 64),)](
        inter, w_dn_fp8, s_dn, idx, wts, out,
        inter.stride(0), inter.stride(1),
        w_dn_fp8.stride(0), w_dn_fp8.stride(1), w_dn_fp8.stride(2),
        s_dn.stride(0), s_dn.stride(1),
        H=h_dim, I=i_dim, TOP_K=top_k, BLOCK_H=64, BLOCK_I=128, num_warps=4,
    )
    return out.view_as(hidden_states)


class FP8Experts(nn.Module):
    """Per-row float8_e4m3fn MoE experts with zero-sync Triton decode."""

    def __init__(self, orig_experts: nn.Module) -> None:
        super().__init__()
        w_gu, s_gu = quantize_fp8_per_row(orig_experts.gate_up_proj.data)
        w_dn, s_dn = quantize_fp8_per_row(orig_experts.down_proj.data)
        self.register_buffer("w_gu_fp8", w_gu)
        self.register_buffer("s_gu", s_gu)
        self.register_buffer("w_dn_fp8", w_dn)
        self.register_buffer("s_dn", s_dn)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[0] == 1 and HAS_TRITON and hidden_states.is_cuda:
            return triton_moe_fp8_decode(hidden_states, self.w_gu_fp8, self.s_gu, self.w_dn_fp8, self.s_dn, top_k_index, top_k_weights)
        final = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=self.w_gu_fp8.shape[0]).permute(2, 1, 0)
        hits = expert_mask.sum(dim=(-1, -2)).nonzero().squeeze(-1)
        for e_id in hits.tolist():
            top_idx, tok_idx = torch.where(expert_mask[e_id])
            w_gu_bf16 = (self.w_gu_fp8[e_id].float() * self.s_gu[e_id].float().unsqueeze(-1)).to(hidden_states.dtype)
            w_dn_bf16 = (self.w_dn_fp8[e_id].float() * self.s_dn[e_id].float().unsqueeze(-1)).to(hidden_states.dtype)
            g, u = F.linear(hidden_states[tok_idx], w_gu_bf16).chunk(2, dim=-1)
            y = F.linear(F.gelu(g, approximate="tanh") * u, w_dn_bf16) * top_k_weights[tok_idx, top_idx, None]
            final.index_add_(0, tok_idx, y.to(hidden_states.dtype))
        return final
