from __future__ import annotations

import argparse
import asyncio
import time
import uuid
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from borealis.checkpoint import DEFAULT_MODEL_ID
from borealis.engine import BorealisEngine


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "borealis2-26b-a4b"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=256, ge=1, le=32768)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stream: bool = False


class CompletionRequest(BaseModel):
    model: str = "borealis2-26b-a4b"
    prompt: str
    max_tokens: int = Field(default=256, ge=1, le=32768)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stream: bool = False


def create_app(engine: BorealisEngine, served_model_name: str, use_cudagraph: bool = True) -> FastAPI:
    """Create an OpenAI-compatible FastAPI server around a BorealisEngine instance."""
    app = FastAPI(title="borealis2-triton", version="0.1.0")
    gen_lock = asyncio.Lock()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
        return {"status": "ok", "model": served_model_name, "quant": engine.quant, "vram_gb": vram_gb}

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": served_model_name, "object": "model", "created": int(time.time()), "owned_by": "borealis2-triton"}],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
        if req.stream:
            raise HTTPException(status_code=400, detail="stream=true is not enabled; pass stream=false")
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        try:
            async with gen_lock:
                res = await asyncio.to_thread(engine.generate_chat, msgs, req.max_tokens, req.temperature, req.top_p, use_cudagraph)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": served_model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": res.text},
                    "finish_reason": "stop" if res.generated_tokens < req.max_tokens else "length",
                }
            ],
            "usage": {
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.generated_tokens,
                "total_tokens": res.prompt_tokens + res.generated_tokens,
            },
        }

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest) -> dict[str, Any]:
        if req.stream:
            raise HTTPException(status_code=400, detail="stream=true is not enabled; pass stream=false")
        try:
            async with gen_lock:
                res = await asyncio.to_thread(engine.generate, req.prompt, req.max_tokens, use_cudagraph, req.temperature, req.top_p)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:24]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": served_model_name,
            "choices": [
                {
                    "index": 0,
                    "text": res.text,
                    "finish_reason": "stop" if res.generated_tokens < req.max_tokens else "length",
                }
            ],
            "usage": {
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.generated_tokens,
                "total_tokens": res.prompt_tokens + res.generated_tokens,
            },
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible server for Borealis 2")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--served-model-name", default="borealis2-26b-a4b")
    parser.add_argument("--quant", default="auto", choices=["auto", "bf16", "fp8", "nf4", "nf4_awq"])
    parser.add_argument("--max-cache-len", type=int, default=8192)
    parser.add_argument("--enable-sparse-prefill", action="store_true", help="Experimental sparse prefill for prompts >= 4096 tokens")
    parser.add_argument("--no-cudagraph", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    engine = BorealisEngine.from_pretrained(
        args.model, max_cache_len=args.max_cache_len, enable_sparse_prefill=args.enable_sparse_prefill, quant=args.quant
    )
    if not args.no_cudagraph:
        _ = engine.generate("Hei", max_new_tokens=4, use_cudagraph=True)
    uvicorn.run(create_app(engine, args.served_model_name, use_cudagraph=not args.no_cudagraph), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
