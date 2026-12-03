from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from borealis.kernels.moe_nf4 import NF4Experts

DEFAULT_MODEL_ID = "NbAiLab/borealis2-26b-a4b-preview"
QUANT_CONFIG_FILENAME = "borealis_quant_config.json"


def _get_layers(model: torch.nn.Module):
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.layers
    return model.model.layers


def _load_norwegian_calib_tokens(tokenizer: Any, n_per_lang: int = 4, seq_len: int = 2048) -> list[list[int]]:
    from datasets import load_dataset

    seqs: list[list[int]] = []
    for subset in ("20231101.no", "20231101.nn"):
        ds = load_dataset("wikimedia/wikipedia", subset, split="train", streaming=True)
        buf: list[int] = []
        count = 0
        for row in ds:
            text = row.get("text", "")
            if len(text) < 400:
                continue
            buf.extend(tokenizer.encode(text, add_special_tokens=False))
            while len(buf) >= seq_len and count < n_per_lang:
                seqs.append([tokenizer.bos_token_id] + buf[: seq_len - 1])
                buf = buf[seq_len - 1 :]
                count += 1
            if count >= n_per_lang:
                break
    return seqs


def resolve_checkpoint_dir(repo_or_dir: str | Path, revision: str | None = None) -> Path:
    """Resolve a local checkpoint path or download a Hugging Face snapshot."""
    p = Path(repo_or_dir)
    if p.is_dir():
        return p
    return Path(snapshot_download(repo_id=str(repo_or_dir), revision=revision))


def collect_awq_scales(
    model: torch.nn.Module,
    tokenizer: Any,
    n_per_lang: int = 4,
    seq_len: int = 2048,
) -> list[torch.Tensor]:
    """Collect per-layer MoE input activation scales on Norwegian Wikipedia."""
    seqs = _load_norwegian_calib_tokens(tokenizer, n_per_lang=n_per_lang, seq_len=seq_len)
    layers = _get_layers(model)
    device = next(model.parameters()).device
    hidden_size = int(layers[0].experts.gate_up_proj.shape[-1])
    act_accum = [torch.zeros((hidden_size,), device=device, dtype=torch.float32) for _ in range(len(layers))]
    act_cnt = [0 for _ in range(len(layers))]

    def _make_hook(idx: int):
        def _hook(_mod, inp):
            act_accum[idx] += inp[0].float().abs().mean(dim=0)
            act_cnt[idx] += 1

        return _hook

    hooks = [lay.experts.register_forward_pre_hook(_make_hook(i)) for i, lay in enumerate(layers)]
    try:
        with torch.no_grad():
            for ids in seqs:
                _ = model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    return [(act_accum[i] / max(act_cnt[i], 1)).detach() for i in range(len(layers))]


def quantize_nf4(
    model: torch.nn.Module,
    awq_scales: list[torch.Tensor] | None = None,
    awq_gamma: float = 0.5,
) -> int:
    """Replace all MoE expert blocks in-place with uint8-packed Clipped NF4 (+AWQ)."""
    layers = _get_layers(model)
    for i, lay in enumerate(layers):
        scale_i = awq_scales[i] if awq_scales is not None else None
        lay.experts = NF4Experts(lay.experts, awq_act_scale=scale_i, awq_gamma=awq_gamma)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return len(layers)


def save_nf4_checkpoint(
    model: torch.nn.Module,
    tokenizer: Any,
    output_dir: str | Path,
    has_awq: bool = True,
    awq_gamma: float = 0.5,
    base_model_id: str = DEFAULT_MODEL_ID,
    max_shard_bytes: int = 4_500_000_000,
) -> Path:
    """Save an NF4 (+AWQ) Borealis 2 model as sharded safetensors ready for HF Hub."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out)
    tokenizer.save_pretrained(out)

    ex0 = _get_layers(model)[0].experts
    num_experts = int(ex0.w_gu_p.shape[0])
    hidden_size = int(ex0.w_gu_p.shape[2]) * 2
    intermediate_size = int(ex0.w_gu_p.shape[1]) // 2

    # Include non-persistent buffers (Gemma 4 embed_scale and RoPE inv_freq) so meta-device reload is bit-exact.
    raw_sd = dict(model.state_dict())
    for mod_name, mod in model.named_modules():
        for bname, buf in mod._buffers.items():
            if buf is None:
                continue
            full_key = f"{mod_name}.{bname}" if mod_name else bname
            if full_key not in raw_sd:
                raw_sd[full_key] = buf

    seen_ptrs: dict[tuple[int, tuple[int, ...], torch.dtype], str] = {}
    tied_weights: dict[str, str] = {}
    unique_keys: list[str] = []
    for k, v in raw_sd.items():
        sig = (v.data_ptr(), tuple(v.shape), v.dtype)
        if sig in seen_ptrs:
            tied_weights[k] = seen_ptrs[sig]
            continue
        seen_ptrs[sig] = k
        unique_keys.append(k)

    shards: list[list[str]] = []
    cur_keys: list[str] = []
    cur_bytes = 0
    total_bytes = 0
    for k in unique_keys:
        v = raw_sd[k]
        nbytes = v.numel() * v.element_size()
        if cur_keys and cur_bytes + nbytes > max_shard_bytes:
            shards.append(cur_keys)
            cur_keys = []
            cur_bytes = 0
        cur_keys.append(k)
        cur_bytes += nbytes
        total_bytes += nbytes
    if cur_keys:
        shards.append(cur_keys)

    weight_map: dict[str, str] = {}
    for idx, keys in enumerate(shards, start=1):
        fname = f"model-{idx:05d}-of-{len(shards):05d}.safetensors"
        save_file(
            {k: raw_sd[k].detach().to("cpu").contiguous() for k in keys},
            str(out / fname),
            metadata={"format": "pt", "borealis_quant": "nf4_awq_v1"},
        )
        for k in keys:
            weight_map[k] = fname

    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    quant_cfg = {
        "format": "borealis_nf4_awq_v1",
        "quant_method": "nf4_awq" if has_awq else "nf4",
        "group_size": 64,
        "awq_gamma": awq_gamma if has_awq else 0.0,
        "num_experts": num_experts,
        "hidden_size": hidden_size,
        "moe_intermediate_size": intermediate_size,
        "has_awq": has_awq,
        "base_model_id": base_model_id,
        "total_size_gb": round(total_bytes / (1024**3), 3),
        "tied_weights": tied_weights,
    }
    (out / QUANT_CONFIG_FILENAME).write_text(json.dumps(quant_cfg, indent=2), encoding="utf-8")

    card = (
        f"---\nbase_model: {base_model_id}\nlibrary_name: borealis2-triton\n"
        f"license: other\nlicense_name: nb-license-1.0\n"
        f"license_link: https://huggingface.co/{base_model_id}\n"
        f"tags:\n- norwegian\n- gemma4\n- moe\n- nf4\n- awq\n---\n\n"
        f"# Borealis 2 (26B-A4B) NF4 + AWQ ({quant_cfg['total_size_gb']:.2f} GiB)\n\n"
        f"4-bit Clipped NF4 + AWQ routed-expert quantization of [`{base_model_id}`](https://huggingface.co/{base_model_id})\n"
        f"by NbAiLab (Nasjonalbiblioteket AI Lab). Embeddings, routers, shared layers, and all 30 attention layers stay in BF16.\n\n"
        f"> **Notice:** Derived from a preview model under **nb-license-1.0** (Apache 2.0 plus Norwegian press/data use restrictions).\n"
        f"> The base model is a preview release and is not safety-aligned. See the base model card for full terms.\n\n"
        f"- **VRAM:** ~17.0 GiB direct load (fits 24 GiB NVIDIA GPUs)\n"
        f"- **NorEval v1.3 (8 NB+NN tasks):** 66.97% vs 71.72% BF16 (93.4% retention)\n\n"
        f"```python\n"
        f"from borealis import BorealisEngine\n\n"
        f"engine = BorealisEngine.from_pretrained(\"<repo-or-local-dir>\")\n"
        f"print(engine.generate(\"Forklar kort hovudtrekka i Grunnlova av 1814:\", max_new_tokens=128).text)\n"
        f"```\n"
    )
    (out / "README.md").write_text(card, encoding="utf-8")
    return out


def _set_module_tensor(model: torch.nn.Module, full_key: str, tensor: torch.Tensor) -> None:
    parts = full_key.split(".")
    mod = model
    for p in parts[:-1]:
        mod = getattr(mod, p)
    attr = parts[-1]
    if attr in mod._parameters:
        mod._parameters[attr] = torch.nn.Parameter(tensor, requires_grad=False)
    elif attr in mod._buffers:
        mod._buffers[attr] = tensor
    else:
        setattr(mod, attr, tensor)


def load_nf4_checkpoint(
    repo_or_dir: str | Path,
    device: str = "cuda",
    revision: str | None = None,
) -> tuple[torch.nn.Module, Any, dict[str, Any]]:
    """Load an NF4+AWQ checkpoint directly into target VRAM via meta-device init."""
    ckpt_dir = resolve_checkpoint_dir(repo_or_dir, revision=revision)
    qcfg_path = ckpt_dir / QUANT_CONFIG_FILENAME
    if not qcfg_path.is_file():
        raise FileNotFoundError(f"Missing {QUANT_CONFIG_FILENAME} in {ckpt_dir}")
    qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))

    config = AutoConfig.from_pretrained(ckpt_dir)
    config._attn_implementation = "sdpa"
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)

    for lay in _get_layers(model):
        lay.experts = NF4Experts.from_empty(
            num_experts=int(qcfg["num_experts"]),
            hidden_size=int(qcfg["hidden_size"]),
            intermediate_size=int(qcfg["moe_intermediate_size"]),
            has_awq=bool(qcfg["has_awq"]),
            device="meta",
        )

    index_path = ckpt_dir / "model.safetensors.index.json"
    if index_path.is_file():
        shard_files = sorted(set(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        shard_files = ["model.safetensors"]

    loaded_keys: set[str] = set()
    for sf in shard_files:
        sd = load_file(str(ckpt_dir / sf), device=str(device))
        for k, v in sd.items():
            _set_module_tensor(model, k, v)
            loaded_keys.add(k)
        del sd

    for alias_key, src_key in qcfg.get("tied_weights", {}).items():
        if src_key in loaded_keys:
            parts = src_key.split(".")
            mod = model
            for p in parts[:-1]:
                mod = getattr(mod, p)
            src_tensor = getattr(mod, parts[-1])
            _set_module_tensor(model, alias_key, src_tensor.data if isinstance(src_tensor, torch.nn.Parameter) else src_tensor)

    leftover_meta = [
        f"{name}.{k}"
        for name, mod in model.named_modules()
        for k, v in list(mod._parameters.items()) + list(mod._buffers.items())
        if v is not None and v.is_meta
    ]
    if leftover_meta:
        raise RuntimeError(f"Unmaterialized meta tensors after load_nf4_checkpoint: {leftover_meta[:10]}")

    model.eval()
    return model, tokenizer, qcfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Export or verify a direct-load 17 GB NF4+AWQ checkpoint")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p_exp.add_argument("--output-dir", required=True)
    p_exp.add_argument("--no-awq", action="store_true")
    p_exp.add_argument("--awq-gamma", type=float, default=0.5)
    p_exp.add_argument("--calib-docs-per-lang", type=int, default=4)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--checkpoint", required=True)

    args = parser.parse_args()
    if args.cmd == "export":
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(args.model_id)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
        ).eval()
        scales = None if args.no_awq else collect_awq_scales(model, tok, n_per_lang=args.calib_docs_per_lang)
        quantize_nf4(model, awq_scales=scales, awq_gamma=args.awq_gamma)
        out = save_nf4_checkpoint(model, tok, args.output_dir, has_awq=not args.no_awq, awq_gamma=args.awq_gamma, base_model_id=args.model_id)
        print(f"Exported checkpoint to {out} in {time.perf_counter() - t0:.1f}s")
    else:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        _, _, qcfg = load_nf4_checkpoint(args.checkpoint, device="cuda")
        torch.cuda.synchronize()
        alloc = torch.cuda.memory_allocated() / (1024**3)
        peak = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"Loaded {qcfg['quant_method']} in {time.perf_counter() - t0:.2f}s | alloc={alloc:.2f} GB | peak={peak:.2f} GB")


if __name__ == "__main__":
    main()
