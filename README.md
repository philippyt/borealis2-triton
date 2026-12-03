# borealis2-triton

PyTorch + Triton inference runtime, FP8 and NF4+AWQ MoE quantization, OpenAI-compatible serving, and an experimental `vLLM 0.34+` sparse-prefill attention plugin for **Borealis 2 (26B-A4B)**.

Built on top of [`NbAiLab/borealis2-26b-a4b-preview`](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview) by **NbAiLab (Nasjonalbiblioteket AI Lab)** and Google's Gemma 4 architecture.

## Which build should I use?

These builds complement the official [`NbAiLab/borealis2-26b-a4b-preview-gguf`](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview-gguf) releases rather than replacing them:

| If you want... | Recommended build |
| :--- | :--- |
| Local chat in LM Studio, Ollama, or `llama.cpp` (Windows / Mac / AMD) | Official HF GGUF (`Q4_K_M` / `Q6_K`) |
| Near-lossless PyTorch GPU serving on 64-80 GiB NVIDIA GPUs (H100 / A100-80GB)* | **`FP8 MoE`** (`26.86 GiB` resident, indistinguishable from BF16 on NorEval) |
| Direct ~17 GiB PyTorch loading or interpretability on a 24 GiB NVIDIA GPU | **`NF4+AWQ`** (`17.03 GiB` peak load, `93.4%` NorEval retention) |
| Experimental sparse prefill on `vLLM 0.34+` (single-request fresh prefill >= 4096 tokens) | **`vLLM 0.34+`** (`BF16` + `CUSTOM` Prism plugin) |

*\*Note: `quant="fp8"` currently loads BF16 first and quantizes in-place (~52 GiB load peak) until a direct-load FP8 checkpoint export is added. Only `NF4+AWQ` supports direct low-VRAM loading today.*

## Benchmarks (NorEval v1.3)

Measured on a single **NVIDIA H100 80GB** with [NorEval v1.3](https://github.com/ltgoslo/noreval/releases/tag/v1.3) (`apply_chat_template=True`, `add_bos_token=True`, sparse prefill off, 8 Bokmål + Nynorsk multiple-choice tasks, `--limit 250` per task). All quantized builds keep embeddings, routers, shared/dense layers, and all 30 attention layers in BF16; only the 128 routed MoE experts are quantized.

| Build | Resident VRAM | NRK Quiz (NB / NN) | NorCSQA (NB / NN) | NorOBQA (NB / NN) | NorTruthfulQA (NB / NN) | Bokmål Avg | Nynorsk Avg | Overall | Retention | H100 Decode (BS=1 CG) |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **BF16** | `48.07 GiB` | `61.6 / 55.2` | `78.0 / 71.6` | `83.2 / 70.0` | `75.2 / 79.0` | `74.50%` | `68.93%` | **`71.72%`** | `100.0%` | `65.8 tok/s` |
| **FP8 MoE** | `26.86 GiB` | `62.0 / 54.0` | `77.2 / 70.5` | `82.8 / 72.2` | `74.4 / 79.0` | `74.10%` | `68.92%` | **`71.51%`** | **`99.7%`** | `66.7 tok/s` |
| **Direct NF4+AWQ** | `17.03 GiB` | `60.4 / 54.4` | `72.4 / 68.4` | `74.0 / 56.7` | `74.0 / 75.4` | `70.20%` | `63.73%` | **`66.97%`** | **`93.4%`** | `54.9-61.8 tok/s` |

- Several Nynorsk splits are small (~57-95 items), so overall stderr is roughly +-1.3 pts: FP8's -0.21 diff is within noise (indistinguishable from BF16), while NF4+AWQ's -4.75 drop is real.
- Direct `NF4+AWQ` checkpoints load via meta-device initialization in **`5.97 s`** with **`17.03 GiB` peak VRAM** (18.29 GB, no 52 GiB load spike).
- FP8 experts store `float8_e4m3fn` weights and upcast to `fp32` inside the Triton decode kernel (weight-only FP8 storage, not FP8 Tensor Core matmuls).
- Decode speeds above are single-request H100 80GB measurements (overhead-bound, not memory-bandwidth-bound).
- Triton kernels require Linux + NVIDIA CUDA (tested on Hopper H100). Not supported on Apple Silicon.

## Quickstart

```bash
pip install -e ".[triton]"
```

**Python / Hugging Face direct load:**
```python
from borealis import BorealisEngine

# Accepts either a Hugging Face repo ID or a local 17 GiB NF4+AWQ checkpoint directory
engine = BorealisEngine.from_pretrained("./borealis2-26b-a4b-nf4-awq")
res = engine.generate("Forklar kort hovudtrekka i den norske Grunnlova av 1814:", max_new_tokens=128)
print(res.text)
```

**Export a direct-load 17 GiB NF4+AWQ checkpoint:**
```bash
python -m borealis.checkpoint export --output-dir ./borealis2-26b-a4b-nf4-awq
```

**OpenAI-compatible server (binds to `127.0.0.1:8000` by default):**
```bash
python -m borealis.serve --model ./borealis2-26b-a4b-nf4-awq --port 8000
```

**Experimental `vLLM 0.34+` sparse-prefill plugin (triggers on fresh prefills >= 4096 tokens):**
```bash
vllm serve NbAiLab/borealis2-26b-a4b-preview --dtype bfloat16 --attention-config.backend CUSTOM
```

## Layout

- `borealis/engine.py`: `BorealisEngine` (`from_pretrained`, `save_pretrained`, `generate`, `generate_chat`, CUDA Graphs; sparse prefill off by default)
- `borealis/checkpoint.py`: sharded safetensors exporter and direct 17 GiB meta-device loader
- `borealis/serve.py`: OpenAI-compatible FastAPI server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`)
- `borealis/vllm_plugin.py`: experimental `BorealisPrismAttentionBackend` registered via `vllm.general_plugins`
- `borealis/kernels/`: Triton kernels (`attention.py`, `moe_bf16.py`, `moe_fp8.py`, `moe_nf4.py`)
- `benchmarks/`: reproducible NorEval v1.3 (`noreval.py`) and uncached vLLM prefill (`vllm_prefill.py`) scripts

## Credits and Model Terms

- **Borealis 2 (26B-A4B):** [NbAiLab (Nasjonalbiblioteket AI Lab)](https://huggingface.co/NbAiLab/borealis2-26b-a4b-preview), released under **nb-license-1.0** (Apache 2.0 plus Norwegian press/data use restrictions). The base model is a preview release and is not safety-aligned.
- **Base architecture:** Google Gemma 4
- **Norwegian evaluation:** [NorEval v1.3](https://github.com/ltgoslo/noreval) (University of Oslo / LTG)
