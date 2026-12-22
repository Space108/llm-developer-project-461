"""Синтез речи: локальный Piper по умолчанию, опционально онлайн Edge TTS.

Выбор задаётся TTS_PROVIDER в окружении (см. voice/config.py). Автопроверка
использует Piper: он работает офлайн и возвращает WAV.
"""

from __future__ import annotations

import asyncio
import io
import logging
import subprocess
import time
import wave
from functools import lru_cache

from piper_tts import PiperVoice

from voice import config

logger = logging.getLogger(__name__)

EDGE_TIMEOUT_SECONDS = 4.0
EDGE_ATTEMPTS = 2


@lru_cache(maxsize=1)
def _load_voice(path: str) -> PiperVoice:
    return PiperVoice.load(path)


def _synthesize_piper(text: str) -> bytes:
    voice = _load_voice(config.PIPER_VOICE)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return buffer.getvalue()


async def _edge_mp3(text: str) -> bytes:
    import edge_tts

    communicate = edge_tts.Communicate(text, config.EDGE_VOICE)
    chunks = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


def _synthesize_edge(text: str) -> bytes:
    """Edge TTS отдаёт MP3, конвертируем в WAV через ffmpeg (нужен в PATH).

    Сервис периодически закрывает соединение до аудио или молчит без ответа,
    поэтому каждую попытку ограничиваем таймаутом, а если все попытки не вышли,
    озвучивает локальный Piper, лишь бы не молчать.
    """
    last_error: Exception | None = None
    for attempt in range(EDGE_ATTEMPTS):
        try:
            mp3 = asyncio.run(
                asyncio.wait_for(_edge_mp3(text), timeout=EDGE_TIMEOUT_SECONDS)
            )
        except Exception as error:  # повторяем сетевой запрос целиком
            last_error = error
            if attempt + 1 < EDGE_ATTEMPTS:
                time.sleep(1)
            continue
        finished = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "wav", "pipe:1"],
            input=mp3,
            capture_output=True,
            check=True,
        )
        return finished.stdout
    logger.warning("Edge TTS недоступен (%s), озвучивает Piper", last_error)
    return _synthesize_piper(text)


def synthesize(text: str) -> bytes:
    """Озвучивает текст в WAV-байты провайдером из TTS_PROVIDER."""
    if config.TTS_PROVIDER == "edge":
        return _synthesize_edge(text)
    return _synthesize_piper(text)
