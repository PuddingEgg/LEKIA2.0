from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

if os.environ.get("LEKIA_WEBUI_DISABLE_LANGSMITH", "true").lower() in {"1", "true", "yes"}:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from asr import build_default_asr_service
from tts import build_default_tts_service
from .chat import ConversationManager
from .expressions import EXPRESSION_PRESETS


APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parent.parent
STATIC_DIR = APP_DIR / "static"
GENERATED_AUDIO_DIR = APP_DIR / "generated_audio"
DATA_DIR = REPO_DIR / "datas"
LIVE2D_CORE_DIR = REPO_DIR / "frontend" / "libe2d_WebSDK" / "Core"
BACKGROUNDS_DIR = STATIC_DIR / "backgrounds"
ALLOWED_BACKGROUND_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif"}


def _parse_relative_model_path(raw_path: str) -> Path:
    normalized = raw_path.replace("\\", "/").strip()
    parts = [part for part in normalized.split("/") if part]
    return Path(*parts)


DEFAULT_MODEL_RELATIVE_PATH = _parse_relative_model_path(
    os.environ.get("LEKIA_LIVE2D_MODEL", r"兔兔1\兔兔\兔兔 .model3.json")
)
EDGE_DEMO_VOICES = [
    "en-US-JennyNeural",
    "en-US-AriaNeural",
    "en-GB-SoniaNeural",
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-XiaoyiNeural",
]


def _static_url(prefix: str, relative_path: Path) -> str:
    return prefix.rstrip("/") + "/" + "/".join(quote(part) for part in relative_path.parts)


def _resolve_model_path() -> tuple[Path, str]:
    model_path = (DATA_DIR / DEFAULT_MODEL_RELATIVE_PATH).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Live2D model not found: {model_path}")
    relative_path = model_path.relative_to(DATA_DIR)
    return model_path, _static_url("/live2d-assets", relative_path)


def _collect_expression_assets(model_path: Path) -> dict[str, dict[str, str]]:
    assets: dict[str, dict[str, str]] = {}
    model_dir = model_path.parent
    for key, preset in EXPRESSION_PRESETS.items():
        expression_path = model_dir / preset.file_name
        if not expression_path.is_file():
            continue
        relative_path = expression_path.relative_to(DATA_DIR)
        assets[key] = {
            "key": preset.key,
            "label": preset.label,
            "url": _static_url("/live2d-assets", relative_path),
        }
    return assets


def _collect_stage_backgrounds() -> list[dict[str, str]]:
    backgrounds: list[dict[str, str]] = [
        {
            "key": "none",
            "label": "No background",
            "url": "",
        }
    ]
    if not BACKGROUNDS_DIR.exists():
        return backgrounds

    for path in sorted(BACKGROUNDS_DIR.iterdir(), key=lambda item: item.name.casefold()):
        if not path.is_file() or path.suffix.lower() not in ALLOWED_BACKGROUND_SUFFIXES:
            continue
        backgrounds.append(
            {
                "key": path.name,
                "label": path.stem,
                "url": f"/static/backgrounds/{quote(path.name)}",
            }
        )
    return backgrounds


def _default_stage_background_key(backgrounds: list[dict[str, str]]) -> str:
    preferred_keys = {
        "default",
        "default.jpg",
        "default.jpeg",
        "default.png",
        "default.webp",
        "default.avif",
        "stage",
        "stage.jpg",
        "stage.jpeg",
        "stage.png",
        "stage.webp",
        "stage.avif",
        "background",
        "background.jpg",
        "background.jpeg",
        "background.png",
        "background.webp",
        "background.avif",
    }
    for item in backgrounds:
        key = str(item.get("key") or "").casefold()
        if item.get("url") and key in preferred_keys:
            return str(item.get("key") or "none")
    for item in backgrounds:
        if item.get("url"):
            return str(item.get("key") or "none")
    return "none"


conversation_manager = ConversationManager()
GENERATED_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
tts_service = build_default_tts_service(REPO_DIR)
asr_service = build_default_asr_service(REPO_DIR)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    user_id: str | None = None
    voice: str | None = None
    enable_tts: bool = False


class ResetRequest(BaseModel):
    session_id: str | None = None
    user_id: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asr_service.on_startup()
    try:
        yield
    finally:
        await asyncio.gather(asr_service.close(), tts_service.close(), return_exceptions=True)


app = FastAPI(title="LEKIA WebUI", version="2.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/generated-audio", StaticFiles(directory=GENERATED_AUDIO_DIR), name="generated-audio")
if DATA_DIR.is_dir():
    app.mount("/live2d-assets", StaticFiles(directory=DATA_DIR), name="live2d-assets")
if LIVE2D_CORE_DIR.is_dir():
    app.mount("/live2d-core", StaticFiles(directory=LIVE2D_CORE_DIR), name="live2d-core")


@app.middleware("http")
async def disable_dev_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith(
        ("/static/", "/api/", "/live2d-assets/", "/live2d-core/")
    ):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/model-config")
async def model_config() -> dict[str, object]:
    # A fresh checkout works without third-party models or browser runtimes.
    model_path, model_url = None, ""
    runtime = (
        STATIC_DIR / "vendor" / "pixi.min.js",
        LIVE2D_CORE_DIR / "live2dcubismcore.min.js",
        STATIC_DIR / "vendor" / "cubism4.min.js",
    )
    if all(path.is_file() for path in runtime):
        try:
            model_path, model_url = _resolve_model_path()
        except (FileNotFoundError, ValueError):
            pass
    model_name = model_path.name.removesuffix(".model3.json") if model_path else "LEKIA"
    stage_backgrounds = _collect_stage_backgrounds()
    default_tts_provider = tts_service.default_provider
    default_voice = tts_service.default_voice_for(default_tts_provider)
    # Leave online voice discovery to the explicit /api/web/tts/voices endpoint.
    recommended_voices = EDGE_DEMO_VOICES
    asr_snapshot = await asr_service.status_snapshot()
    return {
        "model_url": model_url,
        "model_name": model_name,
        "expression_assets": _collect_expression_assets(model_path) if model_path else {},
        "stage_backgrounds": stage_backgrounds,
        "default_stage_background": _default_stage_background_key(stage_backgrounds),
        "recommended_voices": recommended_voices,
        "default_voice": default_voice,
        "default_tts_provider": default_tts_provider,
        "asr": {
            "available": asr_snapshot.available,
            "state": asr_snapshot.state,
            "detail": asr_snapshot.detail,
            "auto_download": asr_snapshot.auto_download,
            "model_directory": asr_snapshot.model_directory,
            "sample_rate": asr_snapshot.sample_rate,
            "provider": asr_snapshot.provider,
        },
        "tts": {
            "default_provider": default_tts_provider,
            "default_voice": default_voice,
            "providers": tts_service.providers_status(),
        },
    }


@app.get("/api/web/asr/status")
async def get_asr_status() -> dict[str, object]:
    snapshot = await asr_service.status_snapshot()
    return {
        "available": snapshot.available,
        "state": snapshot.state,
        "detail": snapshot.detail,
        "auto_download": snapshot.auto_download,
        "model_directory": snapshot.model_directory,
        "sample_rate": snapshot.sample_rate,
        "provider": snapshot.provider,
        "always_listen_supported": False,
    }


@app.post("/api/web/asr")
async def transcribe_audio(request: Request) -> dict[str, str]:
    audio_bytes = await request.body()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="ASR audio body must not be empty")

    try:
        result = await asr_service.transcribe_wav_bytes(audio_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "text": result.text,
        "language": result.language,
    }


@app.get("/api/web/tts/voices")
async def get_tts_voices(provider: str | None = Query(default=None)) -> dict[str, object]:
    provider_name = provider or tts_service.default_provider
    try:
        voices = await tts_service.list_voices(provider_name)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "provider": provider_name,
        "voices": [
            {
                "name": voice.name,
                "short_name": voice.short_name,
                "locale": voice.locale,
                "gender": voice.gender,
                "display_name": voice.display_name,
            }
            for voice in voices
        ],
    }


@app.post("/api/reset")
async def reset(payload: ResetRequest) -> dict[str, str]:
    new_session_id = conversation_manager.reset(payload.session_id, payload.user_id)
    return {"session_id": new_session_id}


@app.post("/api/chat")
async def chat(payload: ChatRequest) -> dict[str, object]:
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        turn = await run_in_threadpool(
            conversation_manager.ask,
            message,
            payload.session_id,
            payload.user_id,
        )
    except Exception as exc:  # pragma: no cover - depends on runtime services
        raise HTTPException(status_code=500, detail="Unable to process this turn.") from exc

    speech_payload: dict[str, str] | None = None
    tts_error: str | None = None
    if payload.enable_tts:
        try:
            speech = await tts_service.synthesize(
                text=turn.reply,
                voice=payload.voice,
            )
            speech_payload = await _store_generated_audio(speech)
        except Exception as exc:  # pragma: no cover - depends on runtime services
            tts_error = str(exc)

    return {
        "session_id": turn.session_id,
        "reply": turn.reply,
        "stage": turn.stage,
        "tools_used": turn.tools_used,
        "affect": turn.affect,
        "rule_stage_hint": turn.rule_stage_hint,
        "stage_decision_reason": turn.stage_decision_reason,
        "stage_decision_blockers": turn.stage_decision_blockers,
        "transition_offer_target": turn.transition_offer_target,
        "homework_route_choice": turn.homework_route_choice,
        "homework_gate_reason": turn.homework_gate_reason,
        "use_tool": turn.use_tool,
        "tts": speech_payload,
        "tts_error": tts_error,
    }


async def _store_generated_audio(speech) -> dict[str, str]:
    file_extension = str(getattr(speech, "file_extension", "") or "bin").lstrip(".") or "bin"
    file_name = f"{int(time.time() * 1000)}-{uuid4().hex}.{file_extension}"
    file_path = GENERATED_AUDIO_DIR / file_name
    await asyncio.to_thread(file_path.write_bytes, speech.audio_bytes)
    return {
        "url": f"/generated-audio/{quote(file_name)}",
        "provider": str(speech.provider),
        "voice": str(speech.voice),
        "mime_type": str(speech.content_type),
    }


def main() -> None:
    import uvicorn

    host = os.environ.get("LEKIA_WEBUI_HOST", "127.0.0.1")
    port = int(os.environ.get("LEKIA_WEBUI_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
