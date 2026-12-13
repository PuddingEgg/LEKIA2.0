from .base import SynthesizedSpeech, TTSProvider, VoiceOption
from .factory import build_default_tts_service
from .providers.edge import EdgeTTSProvider
from .service import TTSService

__all__ = [
    "EdgeTTSProvider",
    "SynthesizedSpeech",
    "TTSProvider",
    "TTSService",
    "VoiceOption",
    "build_default_tts_service",
]
