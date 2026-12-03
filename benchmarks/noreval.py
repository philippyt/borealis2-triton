from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

from borealis.checkpoint import DEFAULT_MODEL_ID, collect_awq_scales, quantize_nf4, save_nf4_checkpoint
from borealis.engine import BorealisEngine

NOREVAL_TASKS = [
    "nrk_quiz_qa_nob_mcf_p0",
    "nrk_quiz_qa_nno_mcf_p0",
    "norcommonsenseqa_nob_mcf_p0",
    "norcommonsenseqa_nno_mcf_p0",
    "noropenbookqa_nob_mcf_p0",
    "noropenbookqa_nno_mcf_p0",
    "nortruthfulqa_mc_nob_mcf_p0",
    "nortruthfulqa_mc_nno_mcf_p0",
]


def _extract_scores(raw: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for task in NOREVAL_TASKS:
        res = raw.get("results", {}).get(task, {})
        val = res.get("acc_norm,none", res.get("acc,none", res.get("acc_norm", res.get("acc"))))
        if val is not None:
            out[task] = round(float(val) * 100.0, 2)
    nob = [v for k, v in out.items() if "_nob_" in k]
    nno = [v for k, v in out.items() if "_nno_" in k]
    out["avg_nob"] = round(sum(nob) / max(len(nob), 1), 2)
    out["avg_nno"] = round(sum(nno) / max(len(nno), 1), 2)
    out["avg_all"] = round(sum(nob + nno) / max(len(nob) + len(nno), 1), 2)
    return out


def _eval_model(model: torch.nn.Module, tokenizer: Any, tm: TaskManager, batch_size: int, limit: int | None) -> dict[str, float]:
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size, dtype="bfloat16", add_bos_token=True)
    raw = simple_evaluate(
        model=lm, tasks=NOREVAL_TASKS, task_manager=tm, batch_size=batch_size, limit=limit, apply_chat_template=True, log_samples=False
    )
    return _extract_scores(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BF16, FP8, and direct 17 GB NF4+AWQ on NorEval v1.3")
    parser.add_argument("--noreval-dir", required=True, help="Path to cloned noreval/tasks directory")
    parser.add_argument("--ckpt-dir", default="./borealis2-26b-a4b-nf4-awq")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--out", default="noreval_results.json")
    args = parser.parse_args()

    tm = TaskManager(include_path=args.noreval_dir)
    report: dict[str, Any] = {"model_id": DEFAULT_MODEL_ID, "device": torch.cuda.get_device_name(0), "limit": args.limit}

    eng = BorealisEngine.from_pretrained(DEFAULT_MODEL_ID, quant="bf16", enable_sparse_prefill=False, enable_fused_moe=False)
    report["bf16"] = {
        "vram_gb": round(torch.cuda.memory_allocated() / (1024**3), 2),
        "noreval": _eval_model(eng.model, eng.tokenizer, tm, args.batch_size, args.limit),
    }

    scales = collect_awq_scales(eng.model, eng.tokenizer, n_per_lang=4, seq_len=2048)
    quantize_nf4(eng.model, awq_scales=scales, awq_gamma=0.5)
    ckpt = save_nf4_checkpoint(eng.model, eng.tokenizer, args.ckpt_dir, has_awq=True, awq_gamma=0.5)
    del eng
    gc.collect()
    torch.cuda.empty_cache()

    eng_fp8 = BorealisEngine.from_pretrained(DEFAULT_MODEL_ID, quant="fp8", enable_sparse_prefill=False)
    report["fp8"] = {
        "vram_gb": round(torch.cuda.memory_allocated() / (1024**3), 2),
        "noreval": _eval_model(eng_fp8.model, eng_fp8.tokenizer, tm, args.batch_size, args.limit),
    }
    del eng_fp8
    gc.collect()
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    eng_nf4 = BorealisEngine.from_pretrained(str(ckpt), quant="auto", enable_sparse_prefill=False)
    torch.cuda.synchronize()
    report["nf4_awq_direct"] = {
        "load_s": round(time.perf_counter() - t0, 2),
        "vram_gb": round(torch.cuda.memory_allocated() / (1024**3), 2),
        "peak_load_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "noreval": _eval_model(eng_nf4.model, eng_nf4.tokenizer, tm, args.batch_size, args.limit),
    }

    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
