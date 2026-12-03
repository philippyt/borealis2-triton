from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch

from borealis.checkpoint import DEFAULT_MODEL_ID
from borealis.vllm_plugin import register_vllm_plugin


def _bench_backend(backend_name: str, max_model_len: int, iters: int) -> dict:
    from vllm import LLM, SamplingParams

    # Disable prefix caching and vary token IDs per run so every measurement is a true cold prefill.
    llm = LLM(
        model=DEFAULT_MODEL_ID,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_batched_tokens=max_model_len,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        attention_config={"backend": backend_name},
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
    )
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1)
    _ = llm.generate(["Hei"], SamplingParams(temperature=0.0, max_tokens=8), use_tqdm=False)

    ttft_ms: dict[str, float] = {}
    for seq_len in (4096, 16384, 32768):
        # Warmup kernel shapes with a throwaway random sequence
        warm_ids = torch.randint(100, 30000, (seq_len,), dtype=torch.long).tolist()
        _ = llm.generate([{"prompt_token_ids": warm_ids}], sp_ttft, use_tqdm=False)

        times = []
        for i in range(iters):
            gen = torch.Generator().manual_seed(1000 + seq_len + i)
            prompt_ids = torch.randint(100, 30000, (seq_len,), generator=gen, dtype=torch.long).tolist()
            t0 = time.perf_counter()
            _ = llm.generate([{"prompt_token_ids": prompt_ids}], sp_ttft, use_tqdm=False)
            times.append((time.perf_counter() - t0) * 1000.0)
        ttft_ms[f"{seq_len // 1024}k"] = round(sum(times) / len(times), 1)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return {"backend": backend_name, "uncached_prefill_ttft_ms": ttft_ms}


def main() -> None:
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    parser = argparse.ArgumentParser(description="Uncached vLLM 0.34+ prefill benchmark (TRITON_ATTN vs CUSTOM plugin)")
    parser.add_argument("--max-model-len", type=int, default=36864)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--out", default="vllm_prefill_results.json")
    args = parser.parse_args()

    register_vllm_plugin()
    res_prism = _bench_backend("CUSTOM", args.max_model_len, args.iters)
    res_stock = _bench_backend("TRITON_ATTN", args.max_model_len, args.iters)

    payload = {
        "model_id": DEFAULT_MODEL_ID,
        "device": torch.cuda.get_device_name(0),
        "prefix_caching": False,
        "stock_triton_attn": res_stock,
        "borealis_prism_plugin": res_prism,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
