from __future__ import annotations

from pathlib import Path

from .providers.edge import EdgeTTSProvider
from .service import TTSService

DEFAULT_TTS_PROVIDER = "edge"
DEFAULT_EDGE_VOICE = "zh-CN-XiaoyiNeural"


def build_default_tts_service(workspace: Path) -> TTSService:
    del workspace
    return TTSService(
        {
            "edge": EdgeTTSProvider(default_voice=DEFAULT_EDGE_VOICE),
        },
        default_provider=DEFAULT_TTS_PROVIDER,
    )
