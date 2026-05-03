import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config
from .pipeline import Pipeline
from .transcribe import WHISPER_MODELS, whisper_cache_status


class SetLLMModel(BaseModel):
    model: str


class SetWhisperModel(BaseModel):
    model: str


class SetAudioSource(BaseModel):
    source: str  # "mic" or "sys"
    enabled: bool


class SetHistory(BaseModel):
    enabled: bool

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class ConnectionManager:
    def __init__(self):
        self.active: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self.last_status: dict | None = None
        self.last_config: dict | None = None

    async def connect(self, ws: WebSocket):
        await ws.accept()
        async with self._lock:
            self.active.add(ws)
            replays = [e for e in (self.last_config, self.last_status) if e is not None]
        for ev in replays:
            try:
                await ws.send_json(ev)
            except Exception:
                pass

    async def disconnect(self, ws: WebSocket):
        async with self._lock:
            self.active.discard(ws)

    async def broadcast(self, event: dict):
        async with self._lock:
            t = event.get("type")
            if t == "status":
                self.last_status = event
            elif t == "config":
                self.last_config = event
            targets = list(self.active)
        dead = []
        for ws in targets:
            try:
                await ws.send_json(event)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self.active.discard(ws)


manager = ConnectionManager()
pipeline: Pipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    cfg = config.load()
    pipeline = Pipeline(cfg, manager.broadcast)
    asyncio.create_task(pipeline.start(), name="pipeline-start")
    try:
        yield
    finally:
        if pipeline is not None:
            await pipeline.stop()


app = FastAPI(lifespan=lifespan)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await manager.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        await manager.disconnect(ws)
    except Exception:
        await manager.disconnect(ws)


@app.get("/api/llm/models")
async def list_llm_models():
    cfg = config.load()
    endpoint = cfg.llm.endpoint.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{endpoint}/api/tags")
            r.raise_for_status()
            data = r.json()
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"upstream {endpoint}: {e}")
    models = [
        {
            "name": m.get("name"),
            "size_gb": round(m.get("size", 0) / (1024 ** 3), 2),
            "family": (m.get("details") or {}).get("family"),
            "param_size": (m.get("details") or {}).get("parameter_size"),
        }
        for m in data.get("models", [])
        if m.get("name") and "embedding" not in m["name"].lower()
    ]
    return {"models": models, "current": cfg.llm.model}


@app.post("/api/llm/model")
async def set_llm_model(body: SetLLMModel):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="pipeline not ready")
    await pipeline.update_llm_model(body.model)
    return {"ok": True, "model": body.model}


@app.get("/api/whisper/models")
async def list_whisper_models():
    cfg = config.load()
    if cfg.transcribe.provider == "openai_compatible":
        endpoint = cfg.transcribe.endpoint.rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(f"{endpoint}/v1/models")
                r.raise_for_status()
                data = r.json()
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"upstream {endpoint}: {e}")
        items = data.get("data") if isinstance(data, dict) else data
        out = []
        for m in items or []:
            mid = m.get("id") if isinstance(m, dict) else None
            if not mid:
                continue
            out.append({
                "name": mid,
                "size_mb": None,
                "tier": None,
                "status": "loaded" if mid == cfg.transcribe.model else "cached",
                "owner": (m.get("owned_by") or "") if isinstance(m, dict) else "",
            })
        return {
            "models": out,
            "current": cfg.transcribe.model,
            "provider": "openai_compatible",
        }
    # local
    out = []
    for m in WHISPER_MODELS:
        status = "loaded" if m["name"] == cfg.transcribe.model else whisper_cache_status(m["name"])
        out.append({**m, "status": status})
    return {"models": out, "current": cfg.transcribe.model, "provider": "local"}


@app.post("/api/whisper/model")
async def set_whisper_model(body: SetWhisperModel):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="pipeline not ready")
    if not any(m["name"] == body.model for m in WHISPER_MODELS):
        raise HTTPException(status_code=400, detail=f"unknown whisper model {body.model!r}")
    try:
        await pipeline.update_whisper_model(body.model)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"ok": True, "model": body.model}


@app.post("/api/llm/history")
async def set_history(body: SetHistory):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="pipeline not ready")
    await pipeline.update_history_enabled(body.enabled)
    return {"ok": True, "enabled": body.enabled, "size": pipeline.cfg.llm.history_size}


@app.post("/api/audio/source")
async def set_audio_source(body: SetAudioSource):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="pipeline not ready")
    if body.source not in ("mic", "sys"):
        raise HTTPException(status_code=400, detail="source must be 'mic' or 'sys'")
    try:
        await pipeline.update_audio_source(body.source, body.enabled)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"ok": True, "source": body.source, "enabled": body.enabled}


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
