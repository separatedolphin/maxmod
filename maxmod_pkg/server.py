"""
MaxMod-Serve OpenAI-Compatible HTTP + SSE Server
================================================
Endpoints:
  - GET  /health
  - GET  /metrics               (live JSON telemetry for HUD & monitoring)
  - GET  /v1/models
  - POST /v1/chat/completions   (streaming SSE + non-streaming, tools/XML tool_calls, <think> reasoning, KV prefix cache)
  - POST /v1/completions        (streaming SSE + non-streaming)
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional, Union

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from maxmod_pkg.engine_runtime import MaxModRuntime
from maxmod_pkg.tool_parser import StreamingOutputParser, parse_assistant_output


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "qwen4-35b-a3b"
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = 0.95
    top_k: Optional[int] = 40
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    stream: bool = False
    stream_options: Optional[Dict[str, Any]] = None
    stop: Optional[Union[str, List[str]]] = None
    repetition_penalty: Optional[float] = 1.0
    reasoning_effort: Optional[str] = None
    enable_thinking: Optional[bool] = None


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "qwen4-35b-a3b"
    prompt: Union[str, List[str]]
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 0.95
    top_k: Optional[int] = 40
    max_tokens: Optional[int] = 256
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    repetition_penalty: Optional[float] = 1.0


def _normalize_stop(stop: Optional[Union[str, List[str]]]) -> List[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop]
    return [str(s) for s in stop if s]


def _map_reasoning_effort(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    v = val.lower().strip()
    if v in ("off", "none", "minimal"):
        return "off"
    if v in ("low",):
        return "low"
    if v in ("medium", "med", "high"):
        return "high"
    if v in ("xhigh", "max"):
        return "xhigh"
    return "low"


def create_app(runtime: MaxModRuntime) -> FastAPI:
    app = FastAPI(title="MaxMod-Serve", version="0.14.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        t = runtime.telemetry_snapshot()
        return {
            "status": "ok",
            "model": t["model_id"],
            "arch": t["arch"],
            "profile": t["profile"],
            "mtp_enabled": t["mtp_enabled"],
            "vram_used_gib": t["vram_used_gib"],
            "rss_gib": t["rss_gib"],
        }

    @app.get("/metrics")
    def metrics():
        return runtime.telemetry_snapshot()

    @app.get("/v1/models")
    def list_models():
        now = int(time.time())
        mid = runtime.pack.model_id
        return {
            "object": "list",
            "data": [
                {
                    "id": mid,
                    "object": "model",
                    "created": now,
                    "owned_by": "maxmod",
                    "context_window": runtime.max_seq,
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest):
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")

        max_toks = req.max_completion_tokens or req.max_tokens or 2048
        temp = 0.0 if req.temperature is None else float(req.temperature)
        top_p = 0.95 if req.top_p is None else float(req.top_p)
        top_k = 40 if req.top_k is None else int(req.top_k)
        rep_pen = 1.0 if req.repetition_penalty is None else float(req.repetition_penalty)
        stop_seqs = _normalize_stop(req.stop)
        effort = _map_reasoning_effort(req.reasoning_effort)

        prompt_str, started_in_think = runtime.format_chat_prompt(
            req.messages,
            tools=req.tools,
            enable_thinking=req.enable_thinking,
            reasoning_effort=effort,
        )
        prompt_ids = runtime.tokenizer.encode(prompt_str, add_special_tokens=False)
        comp_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_name = req.model or runtime.pack.model_id

        if not req.stream:
            res = None
            for ev in runtime.generate_stream(
                prompt_ids,
                max_tokens=max_toks,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=rep_pen,
                stop=stop_seqs,
            ):
                if ev.get("done"):
                    res = ev["result"]
            assert res is not None
            parsed = parse_assistant_output(res.text, tools=req.tools, started_in_think=started_in_think)
            msg: Dict[str, Any] = {
                "role": "assistant",
                "content": parsed.content if parsed.content or not parsed.tool_calls else None,
            }
            if parsed.reasoning_content:
                msg["reasoning_content"] = parsed.reasoning_content
            if parsed.tool_calls:
                msg["tool_calls"] = parsed.tool_calls
            finish = "tool_calls" if parsed.tool_calls else res.finish_reason

            return JSONResponse(
                {
                    "id": comp_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.prompt_tokens + res.completion_tokens,
                        "prompt_tokens_details": {"cached_tokens": res.prefix_cache_hit_tokens},
                    },
                    "maxmod_telemetry": {
                        "prefill_tokens": res.prefill_tokens,
                        "prefill_ms": res.prefill_ms,
                        "prefill_tok_s": res.prefill_tok_s,
                        "ttft_ms": res.ttft_ms,
                        "decode_ms": res.decode_ms,
                        "decode_tok_s": res.decode_tok_s,
                        "mtp_accepted": res.mtp_accepted,
                        "mtp_proposed": res.mtp_proposed,
                    },
                }
            )

        # Streaming SSE path
        include_usage = bool((req.stream_options or {}).get("include_usage", False))

        def event_stream():
            parser = StreamingOutputParser(tools=req.tools, started_in_think=started_in_think)
            sent_role = False
            saw_tool_calls = False
            final_res = None

            def make_chunk(delta: Dict[str, Any], finish_reason: Optional[str] = None, usage: Optional[Dict] = None) -> str:
                payload: Dict[str, Any] = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}] if (delta is not None or finish_reason is not None) else [],
                }
                if usage is not None:
                    payload["usage"] = usage
                return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            yield make_chunk({"role": "assistant", "content": ""})
            sent_role = True

            for ev in runtime.generate_stream(
                prompt_ids,
                max_tokens=max_toks,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=rep_pen,
                stop=stop_seqs,
            ):
                if ev.get("done"):
                    final_res = ev["result"]
                    break
                piece = ev.get("piece", "")
                if not piece:
                    continue
                inc = parser.feed(piece)
                if inc["reasoning"]:
                    yield make_chunk({"reasoning_content": inc["reasoning"]})
                if inc["content"]:
                    yield make_chunk({"content": inc["content"]})
                if inc["tool_calls"]:
                    saw_tool_calls = True
                    yield make_chunk({"tool_calls": inc["tool_calls"]})

            flushed = parser.flush()
            if flushed["reasoning"]:
                yield make_chunk({"reasoning_content": flushed["reasoning"]})
            if flushed["content"]:
                yield make_chunk({"content": flushed["content"]})
            if flushed["tool_calls"]:
                saw_tool_calls = True
                yield make_chunk({"tool_calls": flushed["tool_calls"]})

            finish = "tool_calls" if saw_tool_calls else (final_res.finish_reason if final_res else "stop")
            yield make_chunk({}, finish_reason=finish)

            if include_usage and final_res is not None:
                usage_obj = {
                    "prompt_tokens": final_res.prompt_tokens,
                    "completion_tokens": final_res.completion_tokens,
                    "total_tokens": final_res.prompt_tokens + final_res.completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": final_res.prefix_cache_hit_tokens},
                }
                payload = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": usage_obj,
                }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/v1/completions")
    def completions(req: CompletionRequest):
        prompt_str = req.prompt[0] if isinstance(req.prompt, list) else req.prompt
        prompt_ids = runtime.tokenizer.encode(prompt_str, add_special_tokens=False)
        max_toks = req.max_tokens or 256
        temp = 0.0 if req.temperature is None else float(req.temperature)
        top_p = 0.95 if req.top_p is None else float(req.top_p)
        top_k = 40 if req.top_k is None else int(req.top_k)
        rep_pen = 1.0 if req.repetition_penalty is None else float(req.repetition_penalty)
        stop_seqs = _normalize_stop(req.stop)
        comp_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_name = req.model or runtime.pack.model_id

        if not req.stream:
            res = None
            for ev in runtime.generate_stream(
                prompt_ids, max_tokens=max_toks, temperature=temp, top_p=top_p, top_k=top_k, repetition_penalty=rep_pen, stop=stop_seqs
            ):
                if ev.get("done"):
                    res = ev["result"]
            assert res is not None
            return JSONResponse(
                {
                    "id": comp_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": res.text, "finish_reason": res.finish_reason}],
                    "usage": {
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "total_tokens": res.prompt_tokens + res.completion_tokens,
                    },
                    "maxmod_telemetry": {
                        "prefill_tokens": res.prefill_tokens,
                        "prefill_ms": res.prefill_ms,
                        "prefill_tok_s": res.prefill_tok_s,
                        "ttft_ms": res.ttft_ms,
                        "decode_ms": res.decode_ms,
                        "decode_tok_s": res.decode_tok_s,
                        "mtp_accepted": res.mtp_accepted,
                        "mtp_proposed": res.mtp_proposed,
                    },
                }
            )

        def text_stream():
            final_res = None
            for ev in runtime.generate_stream(
                prompt_ids, max_tokens=max_toks, temperature=temp, top_p=top_p, top_k=top_k, repetition_penalty=rep_pen, stop=stop_seqs
            ):
                if ev.get("done"):
                    final_res = ev["result"]
                    break
                piece = ev.get("piece", "")
                if piece:
                    chunk = {
                        "id": comp_id, "object": "text_completion", "created": created, "model": model_name,
                        "choices": [{"index": 0, "text": piece, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            end_chunk = {
                "id": comp_id, "object": "text_completion", "created": created, "model": model_name,
                "choices": [{"index": 0, "text": "", "finish_reason": final_res.finish_reason if final_res else "stop"}],
            }
            yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(text_stream(), media_type="text/event-stream")

    return app
