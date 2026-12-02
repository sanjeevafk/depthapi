#!/usr/bin/env python3
"""Minimal micro-batched OpenAI-compatible server for local HuggingFace causal LLMs.

Designed for single-T4 / Dual-T4 evaluation of Qwen3.5-4B (4-bit NF4 via bitsandbytes)
with deterministic thinking suppression (`enable_thinking=False`) and dynamic
request batching over `/v1/chat/completions`.
"""
from __future__ import annotations

import argparse
import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "Qwen/Qwen3.5-4B"
    messages: list[ChatMessage]
    temperature: float = 0.0
    max_tokens: int = 384
    stream: bool = False
    response_format: dict[str, Any] | None = None
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)


@dataclass
class _PendingJob:
    prompt: str
    prompt_len_hint: int
    max_tokens: int
    temperature: float
    future: asyncio.Future[dict[str, Any]]


_STATE: dict[str, Any] = {}


def _load_model(model_id: str, load_in_4bit: bool) -> tuple[Any, Any]:
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    kwargs: dict[str, Any] = {"device_map": "auto", "trust_remote_code": True}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tok, model


def _run_batch(tok: Any, model: Any, jobs: list[_PendingJob], model_id: str) -> list[dict[str, Any]]:
    prompts = [j.prompt for j in jobs]
    max_new = max(1, min(128, max(j.max_tokens for j in jobs)))
    do_sample = any(j.temperature > 0.05 for j in jobs)
    temp = max(j.temperature for j in jobs) if do_sample else None

    t0 = time.perf_counter()
    inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new,
        "do_sample": do_sample,
        "pad_token_id": tok.pad_token_id,
    }
    if do_sample and temp is not None:
        gen_kwargs["temperature"] = temp

    with torch.inference_mode():
        outputs = model.generate(**inputs, **gen_kwargs)

    padded_len = int(inputs["input_ids"].shape[1])
    attn_cpu = inputs["attention_mask"].cpu()
    outputs_cpu = outputs.cpu()
    del inputs, outputs
    if torch.cuda.is_available() and padded_len > 512:
        torch.cuda.empty_cache()

    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    results: list[dict[str, Any]] = []
    now = int(time.time())
    for i, job in enumerate(jobs):
        p_toks = int(attn_cpu[i].sum().item())
        gen_seq = outputs_cpu[i][padded_len:].tolist()
        if eos_id is not None and eos_id in gen_seq:
            gen_seq = gen_seq[: gen_seq.index(eos_id)]
        if pad_id is not None:
            gen_seq = [t for t in gen_seq if t != pad_id]
        gen_seq = gen_seq[: job.max_tokens]
        c_toks = len(gen_seq)
        text = tok.decode(gen_seq, skip_special_tokens=True).strip()
        results.append(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                "object": "chat.completion",
                "created": now,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                },
            }
        )
    dt = time.perf_counter() - t0
    vram_gb = (torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    print(f"[LLM] bs={len(jobs)} p_len={padded_len} max_new={max_new} dt={dt:.2f}s ({dt/len(jobs):.2f}s/req) vram={vram_gb:.2f}GB", flush=True)
    return results


def _run_batch_resilient(tok: Any, model: Any, jobs: list[_PendingJob], model_id: str) -> list[dict[str, Any]]:
    """Run batch on GPU, halving on CUDA OOM so ultra-long prompts never crash requests."""
    try:
        return _run_batch(tok, model, jobs, model_id)
    except torch.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if len(jobs) <= 1:
            raise
        mid = len(jobs) // 2
        print(f"[LLM] CUDA OOM on bs={len(jobs)}; splitting into {mid} + {len(jobs) - mid}", flush=True)
        return _run_batch_resilient(tok, model, jobs[:mid], model_id) + _run_batch_resilient(
            tok, model, jobs[mid:], model_id
        )


async def _batch_worker() -> None:
    queue: asyncio.Queue[_PendingJob] = _STATE["queue"]
    tok = _STATE["tok"]
    model = _STATE["model"]
    model_id = _STATE["model_id"]
    max_batch = _STATE["max_batch"]
    batch_wait_s = _STATE["batch_wait_s"]

    while True:
        first = await queue.get()
        batch = [first]
        deadline = time.monotonic() + batch_wait_s
        while len(batch) < max_batch:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            try:
                nxt = await asyncio.wait_for(queue.get(), timeout=rem)
                batch.append(nxt)
            except asyncio.TimeoutError:
                break

        try:
            responses = await asyncio.to_thread(_run_batch_resilient, tok, model, batch, model_id)
            for job, resp in zip(batch, responses):
                if not job.future.done():
                    job.future.set_result(resp)
        except Exception as exc:
            for job in batch:
                if not job.future.done():
                    job.future.set_exception(exc)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    tok, model = _load_model(_STATE["model_id"], _STATE["load_in_4bit"])
    _STATE["tok"] = tok
    _STATE["model"] = model
    _STATE["queue"] = asyncio.Queue()
    worker = asyncio.create_task(_batch_worker())
    try:
        yield
    finally:
        worker.cancel()


app = FastAPI(title="DepthAPI Local OpenAI Server", lifespan=_lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "model": _STATE.get("model_id")}


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": _STATE["model_id"], "object": "model", "owned_by": "local"}],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
    tok = _STATE["tok"]
    enable_thinking = bool(req.chat_template_kwargs.get("enable_thinking", False))
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    prompt = tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    loop = asyncio.get_running_loop()
    fut: asyncio.Future[dict[str, Any]] = loop.create_future()
    job = _PendingJob(
        prompt=prompt,
        prompt_len_hint=len(prompt),
        max_tokens=max(1, req.max_tokens),
        temperature=float(req.temperature or 0.0),
        future=fut,
    )
    await _STATE["queue"].put(job)
    return await fut


def main() -> None:
    parser = argparse.ArgumentParser(description="Micro-batched OpenAI-compatible server for HF causal LLMs")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--batch-wait-ms", type=float, default=30.0)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    _STATE["model_id"] = args.model
    _STATE["max_batch"] = max(1, args.max_batch_size)
    _STATE["batch_wait_s"] = max(0.005, args.batch_wait_ms / 1000.0)
    _STATE["load_in_4bit"] = not args.no_4bit
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
