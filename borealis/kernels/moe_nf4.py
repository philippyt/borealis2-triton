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

NF4_LEVELS = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
]


def pack_nf4_group64(
    w: torch.Tensor,
    clip_ratios: tuple[float, ...] = (0.85, 0.90, 0.95, 1.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [E, N, K] weights into uint8 NF4 [E, N, K//2] and FP16 group-64 scales."""
    n_exp, n_out, k_dim = w.shape
    assert k_dim % 64 == 0
    n_groups = k_dim // 64
    lut = torch.tensor(NF4_LEVELS, device=w.device, dtype=torch.float32)
    mids = 0.5 * (lut[:-1] + lut[1:])

    packed_out = torch.empty((n_exp, n_out, k_dim // 2), device=w.device, dtype=torch.uint8)
    scales_out = torch.empty((n_exp, n_out, n_groups), device=w.device, dtype=torch.float16)

    for e0 in range(0, n_exp, 16):
        e1 = min(e0 + 16, n_exp)
        wf = w[e0:e1].float().reshape(e1 - e0, n_out, n_groups, 64)
        base_absmax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)

        best_err = torch.full((e1 - e0, n_out, n_groups), float("inf"), device=w.device, dtype=torch.float32)
        best_idx = torch.zeros((e1 - e0, n_out, n_groups, 64), device=w.device, dtype=torch.uint8)
        best_sc = base_absmax.squeeze(-1).clone()

        for alpha in clip_ratios:
            sc = base_absmax * alpha
            q_idx = torch.bucketize((wf / sc).clamp(-1.0, 1.0), mids).to(torch.uint8)
            err = (wf - lut[q_idx.long()] * sc).pow(2).mean(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_sc = torch.where(better, sc.squeeze(-1), best_sc)
            best_idx = torch.where(better.unsqueeze(-1), q_idx, best_idx)

        idx_flat = best_idx.reshape(e1 - e0, n_out, k_dim // 2, 2)
        packed_out[e0:e1] = (idx_flat[..., 0] | (idx_flat[..., 1] << 4)).contiguous()
        scales_out[e0:e1] = best_sc.to(torch.float16).contiguous()

    return packed_out, scales_out


if HAS_TRITON:

    @triton.jit
    def _nf4_gate_up_gelu_kernel(
        X_ptr, Wp_ptr, Ws_ptr, LUT_ptr, TopKIdx_ptr, Inter_ptr,
        stride_we, stride_wn, stride_wb,
        stride_se, stride_sn, stride_sg,
        stride_ik, stride_ii,
        H: tl.constexpr, I: tl.constexpr, BLOCK_I: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        k_slot = tl.program_id(1)
        expert_id = tl.load(TopKIdx_ptr + k_slot)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < I
        offs_b = tl.arange(0, 32)

        gate_acc = tl.zeros([BLOCK_I], dtype=tl.float32)
        up_acc = tl.zeros([BLOCK_I], dtype=tl.float32)
        w_base = Wp_ptr + expert_id * stride_we
        s_base = Ws_ptr + expert_id * stride_se

        N_GROUPS: tl.constexpr = H // 64
        for grp in range(0, N_GROUPS):
            x_lo = tl.load(X_ptr + grp * 64 + offs_b * 2).to(tl.float32)
            x_hi = tl.load(X_ptr + grp * 64 + offs_b * 2 + 1).to(tl.float32)
            sg = tl.load(s_base + offs_i * stride_sn + grp * stride_sg, mask=mask_i, other=0.0).to(tl.float32)
            su = tl.load(s_base + (I + offs_i) * stride_sn + grp * stride_sg, mask=mask_i, other=0.0).to(tl.float32)
            bg = tl.load(w_base + offs_i[:, None] * stride_wn + (grp * 32 + offs_b[None, :]) * stride_wb, mask=mask_i[:, None], other=119).to(tl.int32)
            bu = tl.load(w_base + (I + offs_i[:, None]) * stride_wn + (grp * 32 + offs_b[None, :]) * stride_wb, mask=mask_i[:, None], other=119).to(tl.int32)

            g_lo = tl.load(LUT_ptr + (bg & 0x0F))
            g_hi = tl.load(LUT_ptr + ((bg >> 4) & 0x0F))
            u_lo = tl.load(LUT_ptr + (bu & 0x0F))
            u_hi = tl.load(LUT_ptr + ((bu >> 4) & 0x0F))
            gate_acc += tl.sum(g_lo * x_lo[None, :] + g_hi * x_hi[None, :], axis=1) * sg
            up_acc += tl.sum(u_lo * x_lo[None, :] + u_hi * x_hi[None, :], axis=1) * su

        z = 0.7978845608028654 * (gate_acc + 0.044715 * gate_acc * gate_acc * gate_acc)
        e2z = tl.exp(tl.minimum(tl.maximum(2.0 * z, -40.0), 40.0))
        gelu_gate = 0.5 * gate_acc * (1.0 + (e2z - 1.0) / (e2z + 1.0))
        tl.store(Inter_ptr + k_slot * stride_ik + offs_i * stride_ii, (gelu_gate * up_acc).to(Inter_ptr.dtype.element_ty), mask=mask_i)

    @triton.jit
    def _nf4_down_reduce_kernel(
        Inter_ptr, Wp_ptr, Ws_ptr, LUT_ptr, TopKIdx_ptr, TopKW_ptr, Out_ptr,
        stride_ik, stride_ii,
        stride_we, stride_wh, stride_wb,
        stride_se, stride_sh, stride_sg,
        H: tl.constexpr, I: tl.constexpr, TOP_K: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        offs_b = tl.arange(0, 32)
        out_acc = tl.zeros([BLOCK_H], dtype=tl.float32)

        N_GROUPS: tl.constexpr = I // 64
        for k_slot in tl.static_range(0, TOP_K):
            expert_id = tl.load(TopKIdx_ptr + k_slot)
            w_slot = tl.load(TopKW_ptr + k_slot).to(tl.float32)
            w_base = Wp_ptr + expert_id * stride_we
            s_base = Ws_ptr + expert_id * stride_se
            k_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for grp in range(0, N_GROUPS):
                i_lo = tl.load(Inter_ptr + k_slot * stride_ik + (grp * 64 + offs_b * 2) * stride_ii).to(tl.float32)
                i_hi = tl.load(Inter_ptr + k_slot * stride_ik + (grp * 64 + offs_b * 2 + 1) * stride_ii).to(tl.float32)
                sd = tl.load(s_base + offs_h * stride_sh + grp * stride_sg, mask=mask_h, other=0.0).to(tl.float32)
                bd = tl.load(w_base + offs_h[:, None] * stride_wh + (grp * 32 + offs_b[None, :]) * stride_wb, mask=mask_h[:, None], other=119).to(tl.int32)
                d_lo = tl.load(LUT_ptr + (bd & 0x0F))
                d_hi = tl.load(LUT_ptr + ((bd >> 4) & 0x0F))
                k_acc += tl.sum(d_lo * i_lo[None, :] + d_hi * i_hi[None, :], axis=1) * sd
            out_acc += k_acc * w_slot

        tl.store(Out_ptr + offs_h, out_acc.to(Out_ptr.dtype.element_ty), mask=mask_h)


def triton_moe_nf4_decode(
    hidden_states: torch.Tensor,
    w_gu_p: torch.Tensor,
    w_gu_s: torch.Tensor,
    w_dn_p: torch.Tensor,
    w_dn_s: torch.Tensor,
    lut: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    inv_awq_x: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-sync fused Clipped NF4 (+AWQ) MoE decode for T=1 tokens."""
    x = hidden_states.reshape(-1)
    if inv_awq_x is not None:
        x = (x.float() * inv_awq_x).to(x.dtype)
    idx = top_k_index.reshape(-1)
    wts = top_k_weights.reshape(-1)
    h_dim = int(x.shape[0])
    i_dim = int(w_dn_p.shape[2]) * 2
    top_k = int(idx.shape[0])

    inter = torch.empty((top_k, i_dim), device=x.device, dtype=x.dtype)
    out = torch.empty((h_dim,), device=x.device, dtype=x.dtype)
    _nf4_gate_up_gelu_kernel[(triton.cdiv(i_dim, 32), top_k)](
        x, w_gu_p, w_gu_s, lut, idx, inter,
        w_gu_p.stride(0), w_gu_p.stride(1), w_gu_p.stride(2),
        w_gu_s.stride(0), w_gu_s.stride(1), w_gu_s.stride(2),
        inter.stride(0), inter.stride(1),
        H=h_dim, I=i_dim, BLOCK_I=32, num_warps=4,
    )
    _nf4_down_reduce_kernel[(triton.cdiv(h_dim, 64),)](
        inter, w_dn_p, w_dn_s, lut, idx, wts, out,
        inter.stride(0), inter.stride(1),
        w_dn_p.stride(0), w_dn_p.stride(1), w_dn_p.stride(2),
        w_dn_s.stride(0), w_dn_s.stride(1), w_dn_s.stride(2),
        H=h_dim, I=i_dim, TOP_K=top_k, BLOCK_H=64, num_warps=4,
    )
    return out.view_as(hidden_states)


class NF4Experts(nn.Module):
    """Uint8-packed Clipped NF4 (+ optional AWQ input scaling) MoE experts."""

    def __init__(
        self,
        orig_experts: nn.Module | None,
        awq_act_scale: torch.Tensor | None = None,
        awq_gamma: float = 0.5,
    ) -> None:
        super().__init__()
        if orig_experts is None:
            return
        self.register_buffer("lut", torch.tensor(NF4_LEVELS, device=orig_experts.gate_up_proj.device, dtype=torch.float32))

        w_gu = orig_experts.gate_up_proj.data
        if awq_act_scale is not None:
            s = awq_act_scale.float().clamp_min(1e-4).pow(awq_gamma)
            s = s / s.mean()
            w_gu_scaled = (w_gu.float() * s.view(1, 1, -1)).to(w_gu.dtype)
            self.register_buffer("inv_awq_x", (1.0 / s).contiguous())
        else:
            w_gu_scaled = w_gu
            self.inv_awq_x = None

        w_gu_p, w_gu_s = pack_nf4_group64(w_gu_scaled)
        w_dn_p, w_dn_s = pack_nf4_group64(orig_experts.down_proj.data)
        self.register_buffer("w_gu_p", w_gu_p)
        self.register_buffer("w_gu_s", w_gu_s)
        self.register_buffer("w_dn_p", w_dn_p)
        self.register_buffer("w_dn_s", w_dn_s)

    @classmethod
    def from_empty(
        cls,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        has_awq: bool = True,
        device: str | torch.device = "meta",
    ) -> "NF4Experts":
        """Create an empty NF4 expert module for direct meta-device checkpoint loading."""
        mod = cls(orig_experts=None)
        mod.register_buffer("lut", torch.tensor(NF4_LEVELS, device=device, dtype=torch.float32))
        mod.register_buffer("w_gu_p", torch.empty((num_experts, 2 * intermediate_size, hidden_size // 2), device=device, dtype=torch.uint8))
        mod.register_buffer("w_gu_s", torch.empty((num_experts, 2 * intermediate_size, hidden_size // 64), device=device, dtype=torch.float16))
        mod.register_buffer("w_dn_p", torch.empty((num_experts, hidden_size, intermediate_size // 2), device=device, dtype=torch.uint8))
        mod.register_buffer("w_dn_s", torch.empty((num_experts, hidden_size, intermediate_size // 64), device=device, dtype=torch.float16))
        if has_awq:
            mod.register_buffer("inv_awq_x", torch.empty((hidden_size,), device=device, dtype=torch.float32))
        else:
            mod.inv_awq_x = None
        return mod

    def _deq_expert(self, packed: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        n_out, n_bytes = packed.shape
        dim = n_bytes * 2
        pi = packed.to(torch.long)
        unp = torch.stack([self.lut[pi & 0x0F], self.lut[(pi >> 4) & 0x0F]], dim=-1).reshape(n_out, dim // 64, 64)
        return (unp * scales.float().unsqueeze(-1)).reshape(n_out, dim).to(dtype)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[0] == 1 and HAS_TRITON and hidden_states.is_cuda:
            return triton_moe_nf4_decode(
                hidden_states, self.w_gu_p, self.w_gu_s, self.w_dn_p, self.w_dn_s, self.lut, top_k_index, top_k_weights, self.inv_awq_x
            )
        x_in = (hidden_states.float() * self.inv_awq_x.view(1, -1)).to(hidden_states.dtype) if self.inv_awq_x is not None else hidden_states
        final = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=self.w_gu_p.shape[0]).permute(2, 1, 0)
        hits = expert_mask.sum(dim=(-1, -2)).nonzero().squeeze(-1)
        for e_id in hits.tolist():
            top_idx, tok_idx = torch.where(expert_mask[e_id])
            w_gu_bf16 = self._deq_expert(self.w_gu_p[e_id], self.w_gu_s[e_id], hidden_states.dtype)
            w_dn_bf16 = self._deq_expert(self.w_dn_p[e_id], self.w_dn_s[e_id], hidden_states.dtype)
            g, u = F.linear(x_in[tok_idx], w_gu_bf16).chunk(2, dim=-1)
            y = F.linear(F.gelu(g, approximate="tanh") * u, w_dn_bf16) * top_k_weights[tok_idx, top_idx, None]
            final.index_add_(0, tok_idx, y.to(hidden_states.dtype))
        return final
