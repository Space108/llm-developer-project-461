"""Синтез речи через Piper. Голос загружается один раз при первом вызове."""

from __future__ import annotations

import io
import wave
from functools import lru_cache

from piper_tts import PiperVoice

from voice import config


@lru_cache(maxsize=1)
def _load_voice(path: str) -> PiperVoice:
    return PiperVoice.load(path)


def synthesize(text: str) -> bytes:
    """Озвучивает текст в WAV-байты."""
    voice = _load_voice(config.PIPER_VOICE)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return buffer.getvalue()
