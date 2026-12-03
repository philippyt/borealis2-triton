from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from llmcompressor import oneshot
from llmcompressor.modeling.moe.linearize import load_quantizable_moe
from llmcompressor.modifiers.quantization import QuantizationModifier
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Borealis 2 (26B-A4B) as stock-vLLM compressed-tensors FP8-Dynamic")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    with load_quantizable_moe():
        model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map="cpu", use_kernels=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    recipe = QuantizationModifier(
        targets="Linear",
        scheme="FP8_DYNAMIC",
        ignore=IGNORE_PATTERNS,
    )
    oneshot(model=model, recipe=recipe)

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
    print(f"Exported FP8-Dynamic compressed-tensors checkpoint to {out} ({gib:.2f} GiB) in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
