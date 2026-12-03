# borealis2-triton

PyTorch + Triton inference runtime, FP8 and NF4+AWQ MoE quantization, OpenAI-compatible serving, and a native `vLLM 0.34+` sparse-prefill attention plugin for **Borealis 2 (26B-A4B)**.

Built on top of [`NbAiLab/borealis2-26b-a4b-preview`](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview) by **NbAiLab (Nasjonalbiblioteket AI Lab)** and Google's Gemma 4 architecture.

## Which build should I use?

These builds complement the official [`NbAiLab/borealis2-26b-a4b-preview-gguf`](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview-gguf) releases rather than replacing them:

| If you want... | Recommended build |
| :--- | :--- |
| Local chat in LM Studio, Ollama, or `llama.cpp` (Windows / Mac / AMD) | Official HF GGUF (`Q4_K_M` / `Q6_K`) |
| Near-lossless GPU serving on 32-80 GB NVIDIA GPUs (RTX 5090, L40S, A100, H100) | **`FP8 MoE`** (`26.9 GB`, `99.7%` NorEval retention) |
| Direct 17 GB PyTorch loading, interpretability, or QLoRA research on a 24 GB NVIDIA GPU | **`NF4+AWQ`** (`17.0 GB`, `93.4%` NorEval retention) |
| High-throughput multi-user serving with long-context prefill | **`vLLM 0.34+`** (`BF16` + optional `CUSTOM` Prism plugin) |

## Benchmarks (NorEval v1.3)

Measured on a single **NVIDIA H100 80GB** with [NorEval v1.3](https://github.com/ltgoslo/noreval/releases/tag/v1.3) (`apply_chat_template=True`, `add_bos_token=True`, 8 balanced Bokmål + Nynorsk multiple-choice tasks, `--limit 250` per task). All quantized builds keep embeddings, routers, shared/dense layers, and all 30 attention layers in BF16; only the 128 routed MoE experts are quantized.

| Build | VRAM | NRK Quiz (NB / NN) | NorCSQA (NB / NN) | NorOBQA (NB / NN) | NorTruthfulQA (NB / NN) | Bokmål Avg | Nynorsk Avg | Overall | Retention | H100 Decode (BS=1 CG) |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **BF16** | `48.07 GB` | `61.6 / 55.2` | `78.0 / 71.6` | `83.2 / 70.0` | `75.2 / 79.0` | `74.50%` | `68.93%` | **`71.72%`** | `100.0%` | `65.8 tok/s` |
| **FP8 MoE** | `26.86 GB` | `62.0 / 54.0` | `77.2 / 70.5` | `82.8 / 72.2` | `74.4 / 79.0` | `74.10%` | `68.92%` | **`71.51%`** | **`99.7%`** | `66.7 tok/s` |
| **Direct 17 GB NF4+AWQ** | `17.03 GB` | `60.4 / 54.4` | `72.4 / 68.4` | `74.0 / 56.7` | `74.0 / 75.4` | `70.20%` | `63.73%` | **`66.97%`** | **`93.4%`** | `54.9-61.8 tok/s` |

- Direct `NF4+AWQ` checkpoints load via meta-device initialization in **`5.97 s`** with **`17.03 GB` peak VRAM** (no 52 GB load spike).
- Speed numbers above are H100 80GB (`3.35 TB/s`); expect lower tok/s on 24 GB cards scaled by memory bandwidth.
- Triton kernels require Linux + NVIDIA CUDA (native FP8 on Ada / Hopper / Blackwell; Ampere falls back to weight-only). Not supported on Apple Silicon.

## Quickstart

```bash
pip install -e ".[triton]"
```

**Python / Hugging Face direct load:**
```python
from borealis import BorealisEngine

# Accepts either a Hugging Face repo ID or a local 17 GB NF4+AWQ checkpoint directory
engine = BorealisEngine.from_pretrained("NbAiLab/borealis2-26b-a4b-preview", quant="fp8")
res = engine.generate("Forklar kort hovudtrekka i den norske Grunnlova av 1814:", max_new_tokens=128)
print(res.text)
```

**Export a direct-load 17 GB NF4+AWQ checkpoint:**
```bash
python -m borealis.checkpoint export --output-dir ./borealis2-26b-a4b-nf4-awq
```

**OpenAI-compatible server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`):**
```bash
python -m borealis.serve --model ./borealis2-26b-a4b-nf4-awq --port 8000
```

**Native `vLLM 0.34+` attention plugin:**
```bash
vllm serve NbAiLab/borealis2-26b-a4b-preview --dtype bfloat16 --attention-config.backend CUSTOM
```

## Layout

- `borealis/engine.py`: `BorealisEngine` (`from_pretrained`, `save_pretrained`, `generate`, `generate_chat`, CUDA Graphs)
- `borealis/checkpoint.py`: sharded safetensors exporter and direct 17 GB meta-device loader
- `borealis/serve.py`: OpenAI-compatible FastAPI server
- `borealis/vllm_plugin.py`: `BorealisPrismAttentionBackend` registered via `vllm.general_plugins`
- `borealis/kernels/`: Triton kernels (`attention.py`, `moe_bf16.py`, `moe_fp8.py`, `moe_nf4.py`)
- `benchmarks/`: reproducible NorEval v1.3 (`noreval.py`) and uncached vLLM prefill (`vllm_prefill.py`) scripts

## Credits

- **Borealis 2 (26B-A4B):** [NbAiLab (Nasjonalbiblioteket AI Lab)](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview)
- **Base architecture:** Google Gemma 4
- **Norwegian evaluation:** [NorEval v1.3](https://github.com/ltgoslo/noreval) (University of Oslo / LTG)
