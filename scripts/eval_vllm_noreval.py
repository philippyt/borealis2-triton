from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from lm_eval import simple_evaluate
from lm_eval.models.vllm_causallms import VLLM
from lm_eval.tasks import TaskManager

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

NYNORSK_PROMPT = "Forklar kort hovudtrekka i den norske Grunnlova av 1814:"


def _extract_scores(raw: dict[str, Any]) -> dict[str, Any]:
    tasks: dict[str, dict[str, float]] = {}
    for task in NOREVAL_TASKS:
        res = raw.get("results", {}).get(task, {})
        acc = res.get("acc_norm,none", res.get("acc,none", res.get("acc_norm", res.get("acc"))))
        se = res.get("acc_norm_stderr,none", res.get("acc_stderr,none", 0.0))
        if acc is not None:
            tasks[task] = {"acc": round(float(acc) * 100.0, 2), "stderr": round(float(se) * 100.0, 2)}
    nob = [v["acc"] for k, v in tasks.items() if "_nob_" in k]
    nno = [v["acc"] for k, v in tasks.items() if "_nno_" in k]
    all_v = nob + nno
    all_se = [v["stderr"] for v in tasks.values()]
    avg_se = round((sum(s * s for s in all_se) ** 0.5) / max(len(all_se), 1), 2)
    return {
        "tasks": tasks,
        "avg_nob": round(sum(nob) / max(len(nob), 1), 2),
        "avg_nno": round(sum(nno) / max(len(nno), 1), 2),
        "avg_all": round(sum(all_v) / max(len(all_v), 1), 2),
        "avg_all_stderr": avg_se,
    }


def _bench_vllm_serving(model_path: str, max_model_len: int) -> dict[str, Any]:
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.90,
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
    )
    load_s = round(time.perf_counter() - t0, 2)
    sp = SamplingParams(temperature=0.0, max_tokens=64)

    _ = llm.generate(["Hei"], SamplingParams(temperature=0.0, max_tokens=8), use_tqdm=False)

    ts = time.perf_counter()
    chat_prompt = llm.get_tokenizer().apply_chat_template(
        [{"role": "user", "content": NYNORSK_PROMPT}], tokenize=False, add_generation_prompt=True
    )
    out1 = llm.generate([chat_prompt], sp, use_tqdm=False)[0]
    dt1 = time.perf_counter() - ts
    bs1_tps = round(len(out1.outputs[0].token_ids) / max(dt1, 1e-6), 2)

    prompts8 = [
        llm.get_tokenizer().apply_chat_template(
            [{"role": "user", "content": f"{NYNORSK_PROMPT} (del {i + 1})"}], tokenize=False, add_generation_prompt=True
        )
        for i in range(8)
    ]
    ts = time.perf_counter()
    out8 = llm.generate(prompts8, sp, use_tqdm=False)
    dt8 = time.perf_counter() - ts
    bs8_tps = round(sum(len(o.outputs[0].token_ids) for o in out8) / max(dt8, 1e-6), 2)

    sample = out1.outputs[0].text.strip()[:220]
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return {"load_s": load_s, "bs1_tps": bs1_tps, "bs8_tps": bs8_tps, "nynorsk_sample": sample}


def main() -> None:
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    parser = argparse.ArgumentParser(description="Verify a compressed-tensors checkpoint in stock vLLM and score NorEval v1.3")
    parser.add_argument("--model", required=True)
    parser.add_argument("--noreval-dir", default="/workspace/noreval/tasks")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    disk_gib = 0.0
    p = Path(args.model)
    if p.is_dir():
        disk_gib = round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024**3), 2)

    serving = _bench_vllm_serving(args.model, max_model_len=args.max_model_len)

    tm = TaskManager(include_path=args.noreval_dir)
    lm = VLLM(
        pretrained=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.90,
        add_bos_token=True,
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
    )
    t0 = time.perf_counter()
    raw = simple_evaluate(
        model=lm,
        tasks=NOREVAL_TASKS,
        task_manager=tm,
        limit=args.limit,
        apply_chat_template=True,
        log_samples=False,
    )
    eval_s = round(time.perf_counter() - t0, 1)
    noreval = _extract_scores(raw)

    report = {
        "model": args.model,
        "device": torch.cuda.get_device_name(0),
        "disk_gib": disk_gib,
        "limit": args.limit,
        "eval_s": eval_s,
        "vllm_serving": serving,
        "noreval": noreval,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
