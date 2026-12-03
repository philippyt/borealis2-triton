from __future__ import annotations

import logging
import os
import re

import torch
import torch.nn.functional as F

from borealis.kernels.attention import (
    build_topk_block_mask,
    prism_spectral_scores,
    triton_block_sparse_attention,
)

logger = logging.getLogger(__name__)

DEFAULT_GLOBAL_SPARSITY = {5: 0.93, 11: 0.96, 17: 0.90, 23: 0.83, 29: 0.755}
MIN_SPARSE_PREFILL_LEN = int(os.environ.get("BOREALIS_PRISM_MIN_LEN", "4096"))
BLOCK_SIZE = 64
_REGISTERED = False


def _extract_layer_idx(layer: torch.nn.Module) -> int | None:
    for attr in ("layer_name", "prefix", "name"):
        val = getattr(layer, attr, None)
        if isinstance(val, str):
            m = re.search(r"layers\.(\d+)", val)
            if m:
                return int(m.group(1))
    return None


try:
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionBackend,
        TritonAttentionImpl,
        TritonAttentionMetadata,
    )

    class BorealisPrismAttentionImpl(TritonAttentionImpl):
        """TritonAttentionImpl with Prism block-sparse prefill on Borealis 2 global layers."""

        def _can_use_prism(
            self,
            attn_metadata: TritonAttentionMetadata | None,
            output_scale: torch.Tensor | None,
            output_block_scale: torch.Tensor | None,
        ) -> bool:
            if attn_metadata is None or output_scale is not None or output_block_scale is not None:
                return False
            if self.attn_type != AttentionType.DECODER:
                return False
            return self.head_size == 512 and self.sliding_window == (-1, -1) and attn_metadata.max_query_len >= MIN_SPARSE_PREFILL_LEN

        def forward(
            self,
            layer: torch.nn.Module,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: torch.Tensor,
            attn_metadata: TritonAttentionMetadata,
            output: torch.Tensor,
            output_scale: torch.Tensor | None = None,
            output_block_scale: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if not self._can_use_prism(attn_metadata, output_scale, output_block_scale):
                return super().forward(layer, query, key, value, kv_cache, attn_metadata, output, output_scale=output_scale, output_block_scale=output_block_scale)

            q_starts = attn_metadata.query_start_loc.tolist()
            seq_lens = attn_metadata.seq_lens.tolist()
            for i in range(len(seq_lens)):
                q_len = q_starts[i + 1] - q_starts[i]
                if q_len != seq_lens[i] or q_len < MIN_SPARSE_PREFILL_LEN:
                    return super().forward(layer, query, key, value, kv_cache, attn_metadata, output, output_scale=output_scale, output_block_scale=output_block_scale)

            layer_idx = _extract_layer_idx(layer)
            sp = float(DEFAULT_GLOBAL_SPARSITY.get(layer_idx, 0.90)) if layer_idx is not None else 0.90
            scale = float(self.scale)

            for i in range(len(seq_lens)):
                s, e = q_starts[i], q_starts[i + 1]
                t_len = e - s
                q_seq = query[s:e].transpose(0, 1).unsqueeze(0).contiguous()
                k_seq = key[s:e].transpose(0, 1).unsqueeze(0).contiguous()
                v_seq = value[s:e].transpose(0, 1).unsqueeze(0).contiguous()

                rem = t_len % BLOCK_SIZE
                pad = (BLOCK_SIZE - rem) if rem != 0 else 0
                if pad:
                    q_seq = F.pad(q_seq, (0, 0, 0, pad))
                    k_seq = F.pad(k_seq, (0, 0, 0, pad))
                    v_seq = F.pad(v_seq, (0, 0, 0, pad))

                scores = prism_spectral_scores(q_seq, k_seq, block_size=BLOCK_SIZE, scale=scale, low_freq_frac=0.75)
                bmask = build_topk_block_mask(scores, sparsity=sp)
                o_seq = triton_block_sparse_attention(q_seq, k_seq, v_seq, bmask, scale=scale, block_size=BLOCK_SIZE)
                output[s:e].copy_(o_seq[0, :, :t_len, :].transpose(0, 1))

            return output

    class BorealisPrismAttentionBackend(TritonAttentionBackend):
        """Native vLLM 0.34+ attention backend registered on AttentionBackendEnum.CUSTOM."""

        @staticmethod
        def get_name() -> str:
            return "CUSTOM"

        @staticmethod
        def get_impl_cls() -> type[BorealisPrismAttentionImpl]:
            return BorealisPrismAttentionImpl

except ImportError:
    BorealisPrismAttentionBackend = None  # type: ignore[assignment,misc]
    BorealisPrismAttentionImpl = None  # type: ignore[assignment,misc]


def register_vllm_plugin() -> None:
    """Register BorealisPrismAttentionBackend on vLLM's CUSTOM attention slot."""
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    # Built-in CUSTOM enum unpickles cleanly across vLLM's spawned EngineCore workers.
    register_backend(AttentionBackendEnum.CUSTOM, "borealis.vllm_plugin.BorealisPrismAttentionBackend")
    _REGISTERED = True
    logger.info("Registered BorealisPrismAttentionBackend on AttentionBackendEnum.CUSTOM")
