"""
Wooper Enterprise HTTP Inference Server (v0.3.4):
  - Concurrent multi-user async request handling with global concurrency semaphore
  - Simultaneous multi-model residency (/api/load, /api/unload, /api/ps)
  - Full OpenAI API compatibility:
      GET  /v1/models
      POST /v1/chat/completions  (supports both JSON & SSE `stream: true`!)
      POST /v1/completions
      POST /v1/images/generations
  - Enterprise security & ops:
      Bearer API Key authentication (optional via WOOPER_API_KEYS / config)
      Per-client token-bucket rate limiting (HTTP 429)
      Prometheus metrics (/metrics)
      Kubernetes probes (/health/live, /health/ready)
      CORS middleware, X-Request-ID tracing, and JSON audit logging
"""
import asyncio
import json
import time
import uuid
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from .. import __version__
from ..enterprise import EnterpriseConfig, TokenBucketRateLimiter, MetricsRegistry, hash_api_key, write_audit_event
from ..runtime.manager import WooperEngine
from ..resources import InsufficientMemoryError
from ..updater import run_doctor


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    max_tokens: int = 128
    stream: bool = False
    image_path: Optional[str] = None


class CompletionRequest(BaseModel):
    model: str
    prompt: str
    max_tokens: int = 128
    stream: bool = False


class ConvertRequest(BaseModel):
    source: str
    name: Optional[str] = None
    bits: str = "4"


class LoadRequest(BaseModel):
    model: str
    bits: Optional[str] = None
    pinned: bool = False


class UnloadRequest(BaseModel):
    model: Optional[str] = None  # None = unload all


class ImageGenRequest(BaseModel):
    model: str
    prompt: str
    output_path: Optional[str] = None
    width: int = 512
    height: int = 512
    steps: int = 4


class RunRequest(BaseModel):
    model: str
    prompt: str = ""
    image: Optional[str] = None
    output: Optional[str] = None
    max_tokens: int = 128
    width: int = 512
    height: int = 512
    steps: int = 4


def create_app(engine: Optional[WooperEngine] = None, config: Optional[EnterpriseConfig] = None, startup_model: Optional[str] = None) -> FastAPI:
    cfg = config or EnterpriseConfig.from_env_and_file()
    eng = engine or WooperEngine(max_loaded_models=cfg.max_loaded_models)
    if startup_model:
        eng.load_model(startup_model, pinned=True)
    limiter = TokenBucketRateLimiter(cfg.rate_limit_rpm)
    metrics = MetricsRegistry()
    sem = asyncio.Semaphore(cfg.max_concurrent_requests)
    valid_keys = set(cfg.api_keys)

    app = FastAPI(title="Wooper Enterprise AI Inference Engine", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:12]}"
        request.state.req_id = req_id
        resp = await call_next(request)
        resp.headers["X-Request-ID"] = req_id
        return resp

    def verify_auth_and_rate(request: Request) -> str:
        auth = request.headers.get("Authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if valid_keys and token not in valid_keys:
            metrics.record_request(request.url.path, 401, 0.0)
            raise HTTPException(status_code=401, detail="Invalid or missing Bearer API key.")
        client_id = hash_api_key(token) if token else (request.client.host if request.client else "local")
        if not limiter.allow(client_id):
            metrics.record_request(request.url.path, 429, 0.0)
            raise HTTPException(status_code=429, detail=f"Rate limit exceeded ({cfg.rate_limit_rpm} requests/min).")
        return client_id

    # --- Kubernetes & Monitoring Probes (no auth required) ---
    @app.get("/api/health")
    @app.get("/health/live")
    def health_live():
        return {"status": "ok", "engine": "Wooper", "version": __version__}

    @app.get("/health/ready")
    def health_ready():
        st = eng.ps()
        return {"status": "ready", "loaded_models": st["loaded_count"], "vram_free_gb": st["vram_free_gb"]}

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics():
        st = eng.ps()
        return metrics.export_prometheus(
            loaded_models=st["loaded_count"],
            vram_free_gb=st["vram_free_gb"],
            vram_total_gb=st["vram_total_gb"],
            ram_avail_gb=st["ram_avail_gb"],
        )

    # --- Administrative & Multi-Model Pool Management ---
    @app.get("/api/system")
    def system(_: str = Depends(verify_auth_and_rate)):
        return run_doctor()

    @app.get("/api/ps")
    def ps(_: str = Depends(verify_auth_and_rate)):
        return eng.ps()

    @app.get("/api/tags")
    def tags(_: str = Depends(verify_auth_and_rate)):
        return {"models": eng.registry.list_models()}

    @app.get("/v1/models")
    def openai_models(_: str = Depends(verify_auth_and_rate)):
        now = int(time.time())
        loaded_names = {m["name"] for m in eng.list_loaded()}
        data = [
            {
                "id": m["name"],
                "object": "model",
                "created": now,
                "owned_by": "wooper",
                "loaded": m["name"] in loaded_names,
            }
            for m in eng.registry.list_models()
        ]
        return {"object": "list", "data": data}

    @app.post("/api/load")
    async def load_model_api(req: LoadRequest, _: str = Depends(verify_auth_and_rate)):
        bits_val = None if req.bits is None else (req.bits if req.bits == "adaptive" else int(req.bits))
        try:
            return await asyncio.to_thread(eng.load_model, req.model, bits_val, req.pinned)
        except InsufficientMemoryError as e:
            raise HTTPException(status_code=507, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/unload")
    async def unload_model_api(req: Optional[UnloadRequest] = None, _: str = Depends(verify_auth_and_rate)):
        if req and req.model:
            ok = await asyncio.to_thread(eng.unload_model, req.model)
            return {"status": "unloaded" if ok else "not_loaded", "model": req.model}
        n = await asyncio.to_thread(eng.unload_all)
        return {"status": "unloaded_all", "count": n}

    @app.post("/api/convert")
    async def convert(req: ConvertRequest, _: str = Depends(verify_auth_and_rate)):
        bits_val = req.bits if req.bits == "adaptive" else int(req.bits)
        try:
            return await asyncio.to_thread(eng.convert_and_register, req.source, req.name, bits_val)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    # --- OpenAI-Compatible Concurrent Inference Endpoints ---
    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest, request: Request, client_id: str = Depends(verify_auth_and_rate)):
        prompt = req.messages[-1].content if req.messages else ""
        t0 = time.perf_counter()
        metrics.inc_active()
        try:
            async with sem:
                res = await asyncio.to_thread(
                    eng.run,
                    req.model,
                    prompt,
                    req.image_path,
                    None,
                    req.max_tokens,
                )
        except InsufficientMemoryError as e:
            metrics.record_request("/v1/chat/completions", 507, time.perf_counter() - t0)
            raise HTTPException(status_code=507, detail=str(e))
        except Exception as e:
            metrics.record_request("/v1/chat/completions", 500, time.perf_counter() - t0)
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            metrics.dec_active()

        dt = time.perf_counter() - t0
        metrics.record_request("/v1/chat/completions", 200, dt, tokens=res.get("tokens", 0))
        write_audit_event(cfg.audit_log_path, {
            "ts": time.time(), "req_id": request.state.req_id, "client": client_id,
            "model": res["name"], "tokens": res.get("tokens", 0), "latency_ms": round(dt * 1000, 1), "status": 200,
        })

        cid = f"woop-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            async def sse_gen():
                words = res["text"].split(" ")
                for idx, w in enumerate(words):
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": res["name"],
                        "choices": [{"index": 0, "delta": {"content": (w if idx == 0 else " " + w)}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                done_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": res["name"],
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_chunk)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse_gen(), media_type="text/event-stream")

        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": res["name"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": res["text"]}, "finish_reason": "stop"}],
            "usage": {
                "completion_tokens": res["tokens"],
                "tok_per_sec": round(res["tok_per_sec"], 2),
                "elapsed_sec": round(res["elapsed_sec"], 3),
            },
            "wooper": {"plan": res["plan"], "load_stats": res.get("load_stats")},
        }

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, request: Request, client_id: str = Depends(verify_auth_and_rate)):
        chat_req = ChatRequest(model=req.model, messages=[ChatMessage(role="user", content=req.prompt)], max_tokens=req.max_tokens, stream=req.stream)
        return await chat_completions(chat_req, request, client_id)

    @app.post("/v1/images/generations")
    async def image_generations(req: ImageGenRequest, request: Request, client_id: str = Depends(verify_auth_and_rate)):
        t0 = time.perf_counter()
        metrics.inc_active()
        try:
            async with sem:
                res = await asyncio.to_thread(
                    eng.run, req.model, req.prompt, None, req.output_path, 0, req.width, req.height, req.steps
                )
            metrics.record_request("/v1/images/generations", 200, time.perf_counter() - t0)
            return res
        except InsufficientMemoryError as e:
            metrics.record_request("/v1/images/generations", 507, time.perf_counter() - t0)
            raise HTTPException(status_code=507, detail=str(e))
        except Exception as e:
            metrics.record_request("/v1/images/generations", 500, time.perf_counter() - t0)
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            metrics.dec_active()

    @app.post("/api/run")
    @app.post("/v1/images/remove-background")
    async def run_universal(req: RunRequest, request: Request, client_id: str = Depends(verify_auth_and_rate)):
        """Universal one-call inference endpoint (LLM, VLM, Image Gen, ONNX background removal)."""
        t0 = time.perf_counter()
        metrics.inc_active()
        try:
            async with sem:
                res = await asyncio.to_thread(
                    eng.run,
                    req.model,
                    req.prompt,
                    req.image,
                    req.output,
                    req.max_tokens,
                    req.width,
                    req.height,
                    req.steps,
                )
            metrics.record_request("/api/run", 200, time.perf_counter() - t0)
            return res
        except InsufficientMemoryError as e:
            metrics.record_request("/api/run", 507, time.perf_counter() - t0)
            raise HTTPException(status_code=507, detail=str(e))
        except Exception as e:
            metrics.record_request("/api/run", 500, time.perf_counter() - t0)
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            metrics.dec_active()

    return app
