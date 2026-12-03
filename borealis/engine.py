from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import StaticCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from borealis.checkpoint import (
    DEFAULT_MODEL_ID,
    QUANT_CONFIG_FILENAME,
    collect_awq_scales,
    load_nf4_checkpoint,
    quantize_nf4,
    resolve_checkpoint_dir,
    save_nf4_checkpoint,
)
from borealis.kernels.attention import (
    build_topk_block_mask,
    prism_spectral_scores,
    triton_block_sparse_attention,
    triton_sliding_window_attention,
)
from borealis.kernels.moe_bf16 import patch_bf16_moe
from borealis.kernels.moe_fp8 import FP8Experts

DEFAULT_GLOBAL_SPARSITY = {5: 0.93, 11: 0.96, 17: 0.90, 23: 0.83, 29: 0.755}


def encode_prompt_ids(tokenizer: Any, prompt: str) -> list[int]:
    """Encode prompt string with a single leading BOS token (no duplicate BOS on chat templates)."""
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    bos_id = tokenizer.bos_token_id
    if bos_id is not None and (not ids or ids[0] != int(bos_id)):
        ids = [int(bos_id)] + ids
    return ids


def collect_stop_token_ids(
    tokenizer: Any,
    generation_config: Any = None,
    extra: set[int] | None = None,
) -> set[int]:
    """Collect EOS and Gemma 4 turn-stop token IDs from generation_config and tokenizer."""
    stops = set(extra) if extra is not None else set()
    if generation_config is not None:
        cfg_eos = getattr(generation_config, "eos_token_id", None)
        if isinstance(cfg_eos, int):
            stops.add(cfg_eos)
        elif isinstance(cfg_eos, (list, tuple, set)):
            stops.update(int(t) for t in cfg_eos)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        stops.add(int(tokenizer.eos_token_id))
    for tok_str in ("<turn|>", "<end_of_turn>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            stops.add(tid)
    return stops


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float
    decode_ms: float
    decode_tps: float
    e2e_tps: float


class BorealisEngine:
    """PyTorch + Triton inference engine for Borealis 2 (BF16, FP8, or direct-load NF4+AWQ)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        max_cache_len: int = 4096,
        global_sparsity: dict[int, float] | None = None,
        enable_sparse_prefill: bool = False,
        enable_fused_moe: bool = True,
        quant: str = "auto",
        awq_gamma: float = 0.5,
        device: str = "cuda",
        revision: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.max_cache_len = max_cache_len
        self.global_sparsity = dict(global_sparsity) if global_sparsity is not None else dict(DEFAULT_GLOBAL_SPARSITY)
        self.enable_sparse_prefill = enable_sparse_prefill
        self.device = device
        self.quant_config: dict[str, Any] | None = None

        self._orig_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
        if enable_sparse_prefill:
            self._install_sparse_prefill_hook()

        resolved = resolve_checkpoint_dir(model_id, revision=revision) if quant in ("auto", "nf4", "nf4_awq") else None
        if resolved is not None and (resolved / QUANT_CONFIG_FILENAME).is_file():
            self.model, self.tokenizer, self.quant_config = load_nf4_checkpoint(resolved, device=device)
            self.quant = str(self.quant_config.get("quant_method", "nf4_awq"))
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa", revision=revision
            ).eval()
            self.quant = "bf16" if quant == "auto" else quant

            if self.quant in ("nf4", "nf4_awq"):
                scales = collect_awq_scales(self.model, self.tokenizer) if self.quant == "nf4_awq" else None
                quantize_nf4(self.model, awq_scales=scales, awq_gamma=awq_gamma)
            elif self.quant == "fp8":
                layers = self.model.model.language_model.layers if hasattr(self.model.model, "language_model") else self.model.model.layers
                for lay in layers:
                    lay.experts = FP8Experts(lay.experts)
                torch.cuda.empty_cache()
            elif enable_fused_moe:
                patch_bf16_moe(self.model)

        self._static_cache: StaticCache | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._g_tok: torch.Tensor | None = None
        self._g_pos: torch.Tensor | None = None
        self._g_cpos: torch.Tensor | None = None
        self._g_mask_full: torch.Tensor | None = None
        self._g_mask_sw: torch.Tensor | None = None
        self._g_logits: torch.Tensor | None = None
        text_cfg = getattr(self.model.config, "text_config", self.model.config)
        self._sliding_window = int(getattr(text_cfg, "sliding_window", 1024) or 1024)
        self._sw_kv_len: int = self._sliding_window

    @classmethod
    def from_pretrained(cls, repo_or_dir: str | Path, **kwargs: Any) -> "BorealisEngine":
        """Load BF16 or a direct-load 17 GB NF4+AWQ checkpoint from HF Hub or disk."""
        return cls(model_id=str(repo_or_dir), **kwargs)

    def save_pretrained(self, output_dir: str | Path, awq_gamma: float = 0.5) -> Path:
        """Save the current NF4/NF4+AWQ model as an HF-ready sharded safetensors directory."""
        if self.quant not in ("nf4", "nf4_awq"):
            raise ValueError(f"save_pretrained exports NF4/NF4+AWQ checkpoints, got quant={self.quant!r}")
        return save_nf4_checkpoint(
            self.model, self.tokenizer, output_dir, has_awq=(self.quant == "nf4_awq"), awq_gamma=awq_gamma, base_model_id=self.model_id
        )

    def _install_sparse_prefill_hook(self) -> None:
        orig_sdpa = self._orig_sdpa
        engine = self

        def _hybrid_triton_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None, **kwargs):
            t_q, t_k = int(query.shape[2]), int(key.shape[2])
            if engine.enable_sparse_prefill and t_q == t_k and t_q >= 4096 and (t_q % 64 == 0):
                scale = float(scaling if scaling is not None else 1.0)
                if getattr(module, "layer_type", None) != "full_attention":
                    o = triton_sliding_window_attention(query, key, value, window=int(sliding_window or engine._sliding_window), scale=scale)
                    return o.transpose(1, 2).contiguous(), None
                sp = float(engine.global_sparsity.get(int(module.layer_idx), 0.90))
                if sp > 0.0:
                    r_scores = prism_spectral_scores(query, key, block_size=64, scale=scale, low_freq_frac=0.75)
                    bmask = build_topk_block_mask(r_scores, sparsity=sp)
                    o = triton_block_sparse_attention(query, key, value, bmask, scale=scale, block_size=64)
                    return o.transpose(1, 2).contiguous(), None
            return orig_sdpa(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, sliding_window=sliding_window, **kwargs)

        ALL_ATTENTION_FUNCTIONS["sdpa"] = _hybrid_triton_sdpa

    def _ensure_cudagraph(self) -> None:
        if self._graph is not None:
            return
        self._static_cache = StaticCache(
            config=self.model.config, max_batch_size=1, max_cache_len=self.max_cache_len, device=self.device, dtype=torch.bfloat16
        )
        self._g_tok = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._g_pos = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._g_cpos = torch.zeros((1,), dtype=torch.long, device=self.device)

        with torch.no_grad():
            _ = self.model(input_ids=self._g_tok, position_ids=self._g_pos, cache_position=self._g_cpos, past_key_values=self._static_cache, use_cache=True)

        full_kv_len = self.max_cache_len
        sw_kv_len = self.max_cache_len
        layers = self.model.model.language_model.layers if hasattr(self.model.model, "language_model") else self.model.model.layers
        for i, layer in enumerate(layers):
            k_buf = getattr(self._static_cache.layers[i], "keys", None)
            if k_buf is None:
                continue
            if getattr(layer.self_attn, "layer_type", None) == "full_attention":
                full_kv_len = int(k_buf.shape[2])
            else:
                sw_kv_len = int(k_buf.shape[2])
        self._sw_kv_len = sw_kv_len

        neg_inf = torch.finfo(torch.bfloat16).min
        self._g_mask_full = torch.full((1, 1, 1, full_kv_len), neg_inf, dtype=torch.bfloat16, device=self.device)
        self._g_mask_sw = torch.full((1, 1, 1, sw_kv_len), neg_inf, dtype=torch.bfloat16, device=self.device)
        self._g_mask_full[..., 0] = 0.0
        self._g_mask_sw[..., 0] = 0.0
        mask_dict = {"full_attention": self._g_mask_full, "sliding_attention": self._g_mask_sw}

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(3):
                _ = self.model(input_ids=self._g_tok, attention_mask=mask_dict, position_ids=self._g_pos, cache_position=self._g_cpos, past_key_values=self._static_cache, use_cache=True)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.no_grad():
            out = self.model(input_ids=self._g_tok, attention_mask=mask_dict, position_ids=self._g_pos, cache_position=self._g_cpos, past_key_values=self._static_cache, use_cache=True)
            self._g_logits = out.logits[:, -1, :]
        self._graph = graph

    def _reset_static_cache(self) -> None:
        assert self._static_cache is not None
        if hasattr(self._static_cache, "reset"):
            self._static_cache.reset()
        for layer in self._static_cache.layers:
            if getattr(layer, "keys", None) is not None:
                layer.keys.zero_()
            if getattr(layer, "values", None) is not None:
                layer.values.zero_()
            cl = getattr(layer, "cumulative_length", None)
            if cl is not None:
                if isinstance(cl, torch.Tensor):
                    cl.zero_()
                else:
                    layer.cumulative_length = 0

    @torch.no_grad()
    def generate(
        self,
        prompt: str | torch.Tensor,
        max_new_tokens: int = 64,
        use_cudagraph: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop_token_ids: set[int] | None = None,
    ) -> GenerationResult:
        """Run Triton prefill and optional CUDA-Graph decode."""
        if isinstance(prompt, str):
            ids = encode_prompt_ids(self.tokenizer, prompt)
            prompt_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        else:
            prompt_ids = prompt.to(self.device)

        t_p = int(prompt_ids.shape[1])
        if t_p + max_new_tokens > self.max_cache_len:
            raise ValueError(f"prompt ({t_p}) + max_new_tokens ({max_new_tokens}) > max_cache_len ({self.max_cache_len})")

        if use_cudagraph:
            self._ensure_cudagraph()
            self._reset_static_cache()
            cache = self._static_cache
        else:
            cache = StaticCache(config=self.model.config, max_batch_size=1, max_cache_len=self.max_cache_len, device=self.device, dtype=torch.bfloat16)

        def _sample(logits_2d: torch.Tensor) -> torch.Tensor:
            if temperature <= 0.0:
                return logits_2d.argmax(dim=-1, keepdim=True)
            probs = torch.softmax(logits_2d.float() / temperature, dim=-1)
            if 0.0 < top_p < 1.0:
                sp, si = torch.sort(probs, descending=True, dim=-1)
                sp = sp.masked_fill(torch.cumsum(sp, dim=-1) - sp > top_p, 0.0)
                sp = sp / sp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                return si.gather(-1, torch.multinomial(sp, num_samples=1))
            return torch.multinomial(probs, num_samples=1)

        stops = collect_stop_token_ids(self.tokenizer, getattr(self.model, "generation_config", None), stop_token_ids)

        pos_p = torch.arange(t_p, device=self.device).unsqueeze(0)
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        out0 = self.model(
            input_ids=prompt_ids,
            position_ids=pos_p,
            cache_position=pos_p[0],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        next_tok = _sample(out0.logits[:, -1, :])
        torch.cuda.synchronize()
        t_ttft = time.perf_counter()

        gen_ids = [int(next_tok.item())]
        neg_inf = torch.finfo(torch.bfloat16).min

        if use_cudagraph:
            assert self._g_mask_full is not None and self._g_mask_sw is not None
            self._g_mask_full.fill_(neg_inf)
            self._g_mask_full[..., :t_p] = 0.0
            self._g_mask_sw.fill_(neg_inf)
            if self._sw_kv_len < self.max_cache_len:
                self._g_mask_sw[..., : min(t_p, self._sw_kv_len)] = 0.0
            else:
                self._g_mask_sw[..., max(0, t_p - self._sliding_window) : t_p] = 0.0

        for step in range(1, max_new_tokens):
            if gen_ids[-1] in stops:
                break
            cur_pos = t_p + step - 1
            if use_cudagraph:
                assert self._graph is not None and self._g_tok is not None and self._g_pos is not None and self._g_cpos is not None and self._g_logits is not None and self._g_mask_full is not None and self._g_mask_sw is not None
                self._g_tok.copy_(next_tok)
                self._g_pos.fill_(cur_pos)
                self._g_cpos.fill_(cur_pos)
                self._g_mask_full[0, 0, 0, cur_pos] = 0.0
                if self._sw_kv_len < self.max_cache_len:
                    self._g_mask_sw[0, 0, 0, cur_pos % self._sw_kv_len] = 0.0
                else:
                    self._g_mask_sw[0, 0, 0, cur_pos] = 0.0
                    if cur_pos >= self._sliding_window:
                        self._g_mask_sw[0, 0, 0, cur_pos - self._sliding_window] = neg_inf
                self._graph.replay()
                next_tok = _sample(self._g_logits)
            else:
                p_t = torch.tensor([[cur_pos]], dtype=torch.long, device=self.device)
                o = self.model(input_ids=next_tok, position_ids=p_t, cache_position=p_t[0], past_key_values=cache, use_cache=True)
                next_tok = _sample(o.logits[:, -1, :])
            gen_ids.append(int(next_tok.item()))

        torch.cuda.synchronize()
        t_end = time.perf_counter()

        n_gen = len(gen_ids)
        ttft_ms = (t_ttft - t_start) * 1000.0
        decode_ms = (t_end - t_ttft) * 1000.0
        total_ms = (t_end - t_start) * 1000.0
        return GenerationResult(
            text=self.tokenizer.decode(gen_ids, skip_special_tokens=True),
            prompt_tokens=t_p,
            generated_tokens=n_gen,
            ttft_ms=round(ttft_ms, 2),
            decode_ms=round(decode_ms, 2),
            decode_tps=round(max(n_gen - 1, 1) / max(decode_ms / 1000.0, 1e-6), 2),
            e2e_tps=round(n_gen / max(total_ms / 1000.0, 1e-6), 2),
        )

    def generate_chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        use_cudagraph: bool = True,
    ) -> GenerationResult:
        """Apply Borealis 2 chat template and generate."""
        formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.generate(formatted, max_new_tokens=max_new_tokens, use_cudagraph=use_cudagraph, temperature=temperature, top_p=top_p)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Borealis 2 with BorealisEngine")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--quant", default="auto", choices=["auto", "bf16", "fp8", "nf4", "nf4_awq"])
    parser.add_argument("--prompt", default="Forklar kort hovudtrekka i den norske Grunnlova av 1814:")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-cache-len", type=int, default=4096)
    parser.add_argument("--no-cudagraph", action="store_true")
    parser.add_argument("--save-quantized", default=None)
    args = parser.parse_args()

    engine = BorealisEngine.from_pretrained(args.model, max_cache_len=args.max_cache_len, quant=args.quant)
    if args.save_quantized:
        engine.save_pretrained(args.save_quantized)
    _ = engine.generate(args.prompt, max_new_tokens=8, use_cudagraph=not args.no_cudagraph)
    res = engine.generate(args.prompt, max_new_tokens=args.max_new_tokens, use_cudagraph=not args.no_cudagraph)
    vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(f"quant={engine.quant} | vram={vram_gb:.2f} GB | ttft={res.ttft_ms:.1f} ms | decode={res.decode_tps:.1f} tok/s")
    print(res.text)


if __name__ == "__main__":
    main()
