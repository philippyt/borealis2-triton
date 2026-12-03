# borealis2-triton

`compressed-tensors` quantization recipes for stock `vLLM` and a PyTorch + Triton research runtime for **Borealis 2 (26B-A4B)**.

Base model: [`NbAiLab/borealis2-26b-a4b-preview`](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview) (NbAiLab / Nasjonalbiblioteket AI Lab, Gemma 4 architecture).

## Pre-quantized Releases (Stock `vLLM`)

- **FP8-Dynamic (`26.37 GiB`):** [`philippyt/borealis2-26b-a4b-FP8-Dynamic`](https://huggingface.co/philippyt/borealis2-26b-a4b-FP8-Dynamic) (data-free, `98.9%` NorEval retention)
- **W4A16-GPTQ (`17.51 GiB`):** [`philippyt/borealis2-26b-a4b-W4A16-GPTQ`](https://huggingface.co/philippyt/borealis2-26b-a4b-W4A16-GPTQ) (`group_size=64`, `97.7%` NorEval retention)
- **GGUF (llama.cpp / LM Studio / Ollama):** [`NbAiLab/borealis2-26b-a4b-preview-gguf`](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview-gguf)

## Which build to use

| Target | Build |
| :--- | :--- |
| Stock `vLLM` on 32-80 GiB NVIDIA GPUs (RTX 5090, L40S, H100) | [`FP8-Dynamic`](https://huggingface.co/philippyt/borealis2-26b-a4b-FP8-Dynamic) (`26.37 GiB`, `98.9%` retention) |
| Stock `vLLM` on 24 GiB NVIDIA GPUs (RTX 3090 / 4090 / L4) | [`W4A16-GPTQ`](https://huggingface.co/philippyt/borealis2-26b-a4b-W4A16-GPTQ) (`17.51 GiB`, `97.7%` retention) |
| `llama.cpp`, LM Studio, Ollama (Windows / Mac / AMD) | Official [`GGUF`](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview-gguf) (`Q4_K_M` / `Q6_K`) |
| PyTorch hidden-state research, custom Triton kernels, experimental Prism plugin | `borealis/` in this repo (`NF4+AWQ` `17.03 GiB`, `93.4%` retention) |

## Benchmarks (NorEval v1.3)

Hardware: single **NVIDIA H100 80GB**. Eval: [NorEval v1.3](https://github.com/ltgoslo/noreval/releases/tag/v1.3), `apply_chat_template=True`, `add_bos_token=True`, `--limit 250` per task (Nynorsk splits contain 57-95 items; overall stderr ~+-1.37 pts). Text-only tested; vision/audio towers kept in BF16 and untested.

### Stock `vLLM 0.34.0` (`compressed-tensors`, zero `--quantization` flag)

Throughput: Nynorsk chat prompt, `max_tokens=64`, greedy (`temperature=0`), BS=1 and BS=8.

| Build | Disk Size | NRK Quiz (NB/NN) | NorCSQA (NB/NN) | NorOBQA (NB/NN) | NorTruthfulQA (NB/NN) | NB Avg | NN Avg | Overall (stderr) | Retention | H100 BS=1 / BS=8 |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: | ---: | :---: |
| **BF16 (base)** | `48.07 GiB` | `62.0 / 54.4` | `76.8 / 70.5` | `83.2 / 71.1` | `75.6 / 75.4` | `74.40%` | `67.87%` | **`71.14%`** (+-1.36) | `100.0%` | `201.6 / 1,126.3 tok/s` |
| **FP8-Dynamic** | `26.37 GiB` | `62.4 / 55.6` | `76.0 / 70.5` | `81.6 / 66.7` | `74.8 / 75.4` | `73.70%` | `67.06%` | **`70.38%`** (+-1.37) | **`98.9%`** | `183.7 / 1,196.3 tok/s` |
| **W4A16-GPTQ (g=64)** | `17.51 GiB` | `63.2 / 54.8` | `71.2 / 68.4` | `78.4 / 65.6` | `75.6 / 79.0` | `72.10%` | `66.93%` | **`69.52%`** (+-1.37) | **`97.7%`** | `208.7 / 1,396.5 tok/s` |

- `FP8-Dynamic`: data-free per-channel FP8; within 1 stderr of BF16. BS=1 is slower than BF16 due to dynamic per-token activation quantization; on Ampere (A100/3090), vLLM runs FP8 weight-only without FP8 Tensor Core speedup.
- `W4A16-GPTQ`: symmetric 4-bit, `group_size=64` (`704 / 64 = 11`), calibrated on `wikimedia/wikipedia` (`20231101.no` + `20231101.nn`, 64 samples, 32 NB + 32 NN, 50% raw / 50% chat, `max_seq_len=512`). Verified on H100 80GB; 24 GiB card max context not yet directly benchmarked.
- Both keep `embed_tokens`, `lm_head`, MoE `router`, `self_attn`, `vision_tower`, and `audio_tower` in BF16.

### PyTorch + Triton Research Runtime (`borealis/`, `HFLM` backend)

BF16 baseline differs slightly (`71.72%` vs `71.14%` above) due to `HFLM` vs `vLLM` evaluation backends.

| Build | Resident VRAM | NB Avg | NN Avg | Overall | Retention | H100 BS=1 CG |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16** | `48.07 GiB` | `74.50%` | `68.93%` | **`71.72%`** | `100.0%` | `65.8 tok/s` |
| **FP8 MoE** *(weight-only storage, fp32 Triton math)* | `26.86 GiB` | `74.10%` | `68.92%` | **`71.51%`** | **`99.7%`** | `66.7 tok/s` |
| **Direct NF4+AWQ** *(5.97 s meta-device load)* | `17.03 GiB` | `70.20%` | `63.73%` | **`66.97%`** | **`93.4%`** | `54.9-61.8 tok/s` |

## Usage

**Stock `vLLM`:**
```bash
vllm serve philippyt/borealis2-26b-a4b-FP8-Dynamic --dtype bfloat16 --max-model-len 32768
vllm serve philippyt/borealis2-26b-a4b-W4A16-GPTQ --dtype bfloat16 --max-model-len 16384
```

**Reproduce `compressed-tensors` checkpoints:**
```bash
python scripts/quantize_fp8_dynamic.py --output-dir ./borealis2-26b-a4b-FP8-Dynamic
python scripts/quantize_w4a16.py --output-dir ./borealis2-26b-a4b-W4A16-GPTQ
python scripts/eval_vllm_noreval.py --model ./borealis2-26b-a4b-W4A16-GPTQ --out w4a16_noreval.json
```

**PyTorch + Triton runtime:**
```bash
pip install -e ".[triton]"
python -m borealis.checkpoint export --output-dir ./borealis2-26b-a4b-nf4-awq
python -m borealis.serve --model ./borealis2-26b-a4b-nf4-awq --port 8000
```

## Layout

- `scripts/`: `llm-compressor` export recipes (`quantize_fp8_dynamic.py`, `quantize_w4a16.py`) and stock-`vLLM` NorEval runner (`eval_vllm_noreval.py`)
- `borealis/`: PyTorch + Triton runtime (`engine.py`, `checkpoint.py`, `serve.py`, experimental `vllm_plugin.py`, `kernels/`)
- `benchmarks/`: NorEval (`noreval.py`) and uncached vLLM prefill (`vllm_prefill.py`) scripts
- `tests/`: CPU unit tests (`pytest`)

## Credits and Model Terms

- **Base model:** [NbAiLab (Nasjonalbiblioteket AI Lab)](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview), **nb-license-1.0** (Apache 2.0 + Norwegian press/data restrictions; preview release, not safety-aligned).
- **Architecture:** Google Gemma 4
- **Evaluation:** [NorEval v1.3](https://github.com/ltgoslo/noreval) (University of Oslo / LTG)
