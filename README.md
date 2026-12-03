# borealis2-triton

Quantization recipes (`compressed-tensors` for stock `vLLM`) and a hackable PyTorch + Triton research runtime for **Borealis 2 (26B-A4B)**.

Built on top of [`NbAiLab/borealis2-26b-a4b-preview`](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview) by **NbAiLab (Nasjonalbiblioteket AI Lab)** and Google's Gemma 4 architecture.

## Which build should I use?

For production serving, use stock **vLLM** with the `compressed-tensors` checkpoints exported by `scripts/`. Use the PyTorch + Triton runtime in `borealis/` when you want to hack on kernels or inspect hidden states in Python.

| If you want... | Recommended build |
| :--- | :--- |
| Production `vLLM` serving on 32-80 GiB NVIDIA GPUs (RTX 5090, L40S, H100) | **`FP8-Dynamic`** (`compressed-tensors`, `26.37 GiB`, `98.9%` NorEval retention) |
| Production `vLLM` serving on a single 24 GiB NVIDIA GPU (RTX 3090 / 4090 / L4) | **`W4A16-GPTQ`** (`compressed-tensors`, `17.51 GiB`, `97.7%` NorEval retention) |
| Local chat in LM Studio, Ollama, or `llama.cpp` (Windows / Mac / AMD) | Official [`NbAiLab/borealis2-26b-a4b-preview-gguf`](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview-gguf) |
| Hackable PyTorch runtime, custom Triton kernels, or experimental Prism plugin | **`borealis/`** in this repo (`NF4+AWQ` `17.03 GiB`, `93.4%` retention) |

## Benchmarks (NorEval v1.3)

Measured on a single **NVIDIA H100 80GB** with [NorEval v1.3](https://github.com/ltgoslo/noreval/releases/tag/v1.3) (`apply_chat_template=True`, `add_bos_token=True`, `--limit 250` per task). All quantized builds keep embeddings, `lm_head`, MoE routers, vision/audio towers, and all 30 attention layers (`self_attn`) in BF16. Several Nynorsk splits contain 57-95 items, so overall standard error is roughly +-1.37 points.

### Stock `vLLM 0.34.0` (`compressed-tensors`, zero custom code)

| Build | Disk Size | NRK Quiz (NB / NN) | NorCSQA (NB / NN) | NorOBQA (NB / NN) | NorTruthfulQA (NB / NN) | Bokmål Avg | Nynorsk Avg | Overall (stderr) | Retention | H100 BS=1 / BS=8 |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: | ---: | :---: |
| **BF16 (base)** | `48.07 GiB` | `62.0 / 54.4` | `76.8 / 70.5` | `83.2 / 71.1` | `75.6 / 75.4` | `74.40%` | `67.87%` | **`71.14%`** (+-1.36) | `100.0%` | `201.6 / 1,126.3 tok/s` |
| **FP8-Dynamic** | `26.37 GiB` | `62.4 / 55.6` | `76.0 / 70.5` | `81.6 / 66.7` | `74.8 / 75.4` | `73.70%` | `67.06%` | **`70.38%`** (+-1.37) | **`98.9%`** | `183.7 / 1,196.3 tok/s` |
| **W4A16-GPTQ (g=64)** | `17.51 GiB` | `63.2 / 54.8` | `71.2 / 68.4` | `78.4 / 65.6` | `75.6 / 79.0` | `72.10%` | `66.93%` | **`69.52%`** (+-1.37) | **`97.7%`** | `208.7 / 1,396.5 tok/s` |

- `FP8-Dynamic` is within 1 standard error of BF16 (statistically indistinguishable).
- `W4A16-GPTQ` uses `group_size=64` so it divides Gemma 4's `moe_intermediate_size=704` evenly (`704 / 64 = 11`), calibrated on mixed Bokmål and Nynorsk text/chat.
- Both load directly in stock `vLLM` with no `--quantization` flag and no custom plugin.

### Hackable PyTorch + Triton Runtime (`borealis/`, `HFLM`)

| Build | Resident VRAM | Bokmål Avg | Nynorsk Avg | Overall | Retention | H100 BS=1 CG |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16** | `48.07 GiB` | `74.50%` | `68.93%` | **`71.72%`** | `100.0%` | `65.8 tok/s` |
| **FP8 MoE** *(weight-only storage, fp32 Triton math)* | `26.86 GiB` | `74.10%` | `68.92%` | **`71.51%`** | **`99.7%`** | `66.7 tok/s` |
| **Direct NF4+AWQ** *(5.97 s direct load)* | `17.03 GiB` | `70.20%` | `63.73%` | **`66.97%`** | **`93.4%`** | `54.9-61.8 tok/s` |

## Quickstart

**1. Reproduce the stock-`vLLM` `compressed-tensors` checkpoints (`llm-compressor`):**
```bash
python scripts/quantize_fp8_dynamic.py --output-dir ./borealis2-26b-a4b-FP8-Dynamic
python scripts/quantize_w4a16.py --output-dir ./borealis2-26b-a4b-W4A16-GPTQ
python scripts/eval_vllm_noreval.py --model ./borealis2-26b-a4b-W4A16-GPTQ --out w4a16_noreval.json
```

**2. Serve with stock `vLLM`:**
```bash
vllm serve ./borealis2-26b-a4b-FP8-Dynamic --dtype bfloat16 --max-model-len 32768
vllm serve ./borealis2-26b-a4b-W4A16-GPTQ --dtype bfloat16 --max-model-len 16384
```

**3. Use the hackable PyTorch + Triton runtime (`borealis/`):**
```bash
pip install -e ".[triton]"
python -m borealis.checkpoint export --output-dir ./borealis2-26b-a4b-nf4-awq
python -m borealis.serve --model ./borealis2-26b-a4b-nf4-awq --port 8000
```

## Layout

- `scripts/`: `llm-compressor` recipes (`quantize_fp8_dynamic.py`, `quantize_w4a16.py`) and stock-`vLLM` NorEval runner (`eval_vllm_noreval.py`)
- `borealis/`: PyTorch + Triton research runtime (`engine.py`, `checkpoint.py`, `serve.py`, experimental `vllm_plugin.py`, and `kernels/`)
- `benchmarks/`: NorEval and uncached vLLM prefill benchmarks
- `tests/`: CPU unit tests (`pytest`)

## Credits and Model Terms

- **Borealis 2 (26B-A4B):** [NbAiLab (Nasjonalbiblioteket AI Lab)](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview), released under **nb-license-1.0** (Apache 2.0 plus Norwegian press/data use restrictions). The base model is a preview release and is not safety-aligned.
- **Base architecture:** Google Gemma 4
- **Norwegian evaluation:** [NorEval v1.3](https://github.com/ltgoslo/noreval) (University of Oslo / LTG)
