from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _bf16_gate_up_gelu_kernel(
        X_ptr, W_ptr, TopKIdx_ptr, Inter_ptr,
        stride_we, stride_wn, stride_wh,
        stride_ik, stride_ii,
        H: tl.constexpr, I: tl.constexpr,
        BLOCK_I: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        k_slot = tl.program_id(1)
        expert_id = tl.load(TopKIdx_ptr + k_slot)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < I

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

        z = 0.7978845608028654 * (gate_acc + 0.044715 * gate_acc * gate_acc * gate_acc)
        e2z = tl.exp(tl.minimum(tl.maximum(2.0 * z, -40.0), 40.0))
        gelu_gate = 0.5 * gate_acc * (1.0 + (e2z - 1.0) / (e2z + 1.0))
        tl.store(Inter_ptr + k_slot * stride_ik + offs_i * stride_ii, (gelu_gate * up_acc).to(Inter_ptr.dtype.element_ty), mask=mask_i)

    @triton.jit
    def _bf16_down_reduce_kernel(
        Inter_ptr, Wdown_ptr, TopKIdx_ptr, TopKW_ptr, Out_ptr,
        stride_ik, stride_ii,
        stride_we, stride_wh, stride_wi,
        H: tl.constexpr, I: tl.constexpr, TOP_K: tl.constexpr,
        BLOCK_H: tl.constexpr, BLOCK_I: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        out_acc = tl.zeros([BLOCK_H], dtype=tl.float32)

        for k_slot in tl.static_range(0, TOP_K):
            expert_id = tl.load(TopKIdx_ptr + k_slot)
            w_k = tl.load(TopKW_ptr + k_slot).to(tl.float32)
            wd_base = Wdown_ptr + expert_id * stride_we
            dot_k = tl.zeros([BLOCK_H], dtype=tl.float32)
            for i0 in range(0, I, BLOCK_I):
                offs_i = i0 + tl.arange(0, BLOCK_I)
                mask_i = offs_i < I
                inter_v = tl.load(Inter_ptr + k_slot * stride_ik + offs_i * stride_ii, mask=mask_i, other=0.0).to(tl.float32)
                wd = tl.load(wd_base + offs_h[:, None] * stride_wh + offs_i[None, :] * stride_wi, mask=mask_h[:, None] & mask_i[None, :], other=0.0).to(tl.float32)
                dot_k += tl.sum(wd * inter_v[None, :], axis=1)
            out_acc += dot_k * w_k

        tl.store(Out_ptr + offs_h, out_acc.to(Out_ptr.dtype.element_ty), mask=mask_h)


def triton_moe_bf16_decode(
    hidden_states: torch.Tensor,
    gate_up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync fused BF16 MoE decode for T=1 tokens."""
    h_dim = hidden_states.shape[-1]
    i_dim = down_proj.shape[-1]
    top_k = top_k_index.shape[-1]

    x_1d = hidden_states.view(h_dim).contiguous()
    idx_1d = top_k_index.view(top_k).contiguous()
    w_1d = top_k_weights.view(top_k).contiguous()
    inter = torch.empty((top_k, i_dim), device=hidden_states.device, dtype=hidden_states.dtype)
    out = torch.empty((h_dim,), device=hidden_states.device, dtype=hidden_states.dtype)

    _bf16_gate_up_gelu_kernel[(triton.cdiv(i_dim, 32), top_k)](
        x_1d, gate_up_proj, idx_1d, inter,
        gate_up_proj.stride(0), gate_up_proj.stride(1), gate_up_proj.stride(2),
        inter.stride(0), inter.stride(1),
        H=h_dim, I=i_dim, BLOCK_I=32, BLOCK_H=128, num_warps=4,
    )
    _bf16_down_reduce_kernel[(triton.cdiv(h_dim, 32),)](
        inter, down_proj, idx_1d, w_1d, out,
        inter.stride(0), inter.stride(1),
        down_proj.stride(0), down_proj.stride(1), down_proj.stride(2),
        H=h_dim, I=i_dim, TOP_K=top_k, BLOCK_H=32, BLOCK_I=128, num_warps=4,
    )
    return out.view_as(hidden_states)


def patch_bf16_moe(model: torch.nn.Module) -> int:
    """Patch Gemma 4 MoE expert layers to use zero-sync Triton decode at T=1."""
    layers = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers
    patched = 0
    for layer in layers:
        if hasattr(layer, "experts"):
            exp = layer.experts
            orig_fwd = exp.forward

            def _make_fast_fwd(mod_ref, fallback):
                def _fast_fwd(hidden_states, top_k_index, top_k_weights):
                    if hidden_states.shape[0] == 1 and HAS_TRITON and hidden_states.is_cuda:
                        return triton_moe_bf16_decode(
                            hidden_states, mod_ref.gate_up_proj, mod_ref.down_proj, top_k_index, top_k_weights
                        )
                    return fallback(hidden_states, top_k_index, top_k_weights)

                return _fast_fwd

            exp.forward = _make_fast_fwd(exp, orig_fwd)
            patched += 1
    return patched
