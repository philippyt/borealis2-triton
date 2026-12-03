from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme, QuantizationStrategy, QuantizationType
from datasets import Dataset, load_dataset
from llmcompressor import oneshot
from llmcompressor.modeling.moe.linearize import load_quantizable_moe
from llmcompressor.modifiers.quantization import GPTQModifier
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

DEFAULT_MODEL_ID = "NbAiLab/borealis2-26b-a4b-preview"

IGNORE_PATTERNS = [
    "lm_head",
    "re:.*router.*",
    "re:.*self_attn.*",
    "re:.*vision_tower.*",
    "re:.*audio_tower.*",
    "re:.*embed_vision.*",
    "re:.*embed_audio.*",
    "re:.*multi_modal_projector.*",
]


def _build_norwegian_calib_dataset(tokenizer, num_samples: int, max_seq_len: int) -> Dataset:
    per_lang = max(1, num_samples // 2)
    texts: list[str] = []
    for subset in ("20231101.no", "20231101.nn"):
        ds = load_dataset("wikimedia/wikipedia", subset, split="train", streaming=True)
        count = 0
        for row in ds:
            text = row.get("text", "").strip()
            if len(text) < 800:
                continue
            # Mix raw Norwegian text and chat-formatted turns so calibration matches both completion and chat serving.
            if count % 2 == 0:
                formatted = tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "Oppsummer følgjande norske tekst kort og presist:"},
                        {"role": "assistant", "content": text[:3000]},
                    ],
                    tokenize=False,
                )
            else:
                formatted = text[:3500]
            texts.append(formatted)
            count += 1
            if count >= per_lang:
                break
    return Dataset.from_dict({"text": texts})


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Borealis 2 (26B-A4B) as stock-vLLM compressed-tensors W4A16 (GPTQ)")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-calibration-samples", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    args = parser.parse_args()

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    calib_ds = _build_norwegian_calib_dataset(tokenizer, args.num_calibration_samples, args.max_seq_len)
    with load_quantizable_moe():
        model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map="cpu", use_kernels=False)

    # group_size=64 divides Gemma 4's moe_intermediate_size=704 evenly (704 / 64 = 11).
    w4_scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=4,
            type=QuantizationType.INT,
            symmetric=True,
            strategy=QuantizationStrategy.GROUP,
            group_size=64,
        ),
    )
    recipe = GPTQModifier(
        config_groups={"group_0": w4_scheme},
        ignore=IGNORE_PATTERNS,
    )
    oneshot(
        model=model,
        dataset=calib_ds,
        recipe=recipe,
        max_seq_length=args.max_seq_len,
        num_calibration_samples=len(calib_ds),
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), save_compressed=True)
    tokenizer.save_pretrained(str(out))
    # Preserve regex for Gemma 4 K==V global layers where v_proj is absent in HF but fused into qkv_proj in vLLM.
    cfg_path = out / "config.json"
    cfg = __import__("json").loads(cfg_path.read_text(encoding="utf-8"))
    ign = cfg.get("quantization_config", {}).get("ignore", [])
    if "re:.*self_attn.*" not in ign:
        ign.append("re:.*self_attn.*")
        cfg["quantization_config"]["ignore"] = ign
        cfg_path.write_text(__import__("json").dumps(cfg, indent=2), encoding="utf-8")
    try:
        proc = AutoProcessor.from_pretrained(args.model_id)
        proc.save_pretrained(str(out))
    except Exception:
        pass

    gib = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / (1024**3)
    print(f"Exported W4A16-GPTQ compressed-tensors checkpoint to {out} ({gib:.2f} GiB) in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
