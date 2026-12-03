from __future__ import annotations

import types

from fastapi.testclient import TestClient

from borealis.engine import GenerationResult
from borealis.serve import create_app
from borealis.vllm_plugin import _extract_layer_idx


class _StubEngine:
    model_id = "NbAiLab/borealis2-26b-a4b-preview"
    quant = "nf4_awq"

    def generate(self, prompt: str, max_new_tokens: int = 64, use_cudagraph: bool = True, temperature: float = 0.0, top_p: float = 1.0) -> GenerationResult:
        return GenerationResult(text=f"ok:{prompt[:12]}", prompt_tokens=8, generated_tokens=4, ttft_ms=10.0, decode_ms=60.0, decode_tps=50.0, e2e_tps=45.0)

    def generate_chat(self, messages: list[dict[str, str]], max_new_tokens: int = 256, temperature: float = 0.0, top_p: float = 1.0, use_cudagraph: bool = True) -> GenerationResult:
        return self.generate(messages[-1]["content"], max_new_tokens=max_new_tokens, use_cudagraph=use_cudagraph, temperature=temperature, top_p=top_p)


def test_openai_server_routes() -> None:
    app = create_app(_StubEngine(), served_model_name="borealis2-26b-a4b", use_cudagraph=False)  # type: ignore[arg-type]
    client = TestClient(app)

    assert client.get("/health").json()["quant"] == "nf4_awq"
    assert client.get("/v1/models").json()["data"][0]["id"] == "borealis2-26b-a4b"

    chat = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hei Noreg"}], "max_tokens": 16})
    assert chat.status_code == 200
    assert chat.json()["choices"][0]["message"]["content"] == "ok:Hei Noreg"

    cmpl = client.post("/v1/completions", json={"prompt": "Grunnlova", "max_tokens": 16})
    assert cmpl.status_code == 200
    assert cmpl.json()["choices"][0]["text"] == "ok:Grunnlova"

    assert client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hei"}], "stream": True}).status_code == 400


def test_vllm_layer_idx_parser() -> None:
    assert _extract_layer_idx(types.SimpleNamespace(layer_name="language_model.model.layers.17.self_attn.attn")) == 17  # type: ignore[arg-type]
    assert _extract_layer_idx(types.SimpleNamespace(prefix="model.layers.29.self_attn")) == 29  # type: ignore[arg-type]
    assert _extract_layer_idx(types.SimpleNamespace(layer_name="vision_tower.encoder")) is None  # type: ignore[arg-type]
