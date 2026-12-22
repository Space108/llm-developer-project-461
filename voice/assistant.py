"""Голосовой ход: распознать речь, выбрать ответ, озвучить, записать в журнал."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field

from voice import clinic, llm
from voice.asr import make_recognizer
from voice.normalize import normalize
from voice.tts import synthesize


@dataclass
class Session:
    messages: list[dict] = field(default_factory=list)


class Assistant:
    def __init__(self) -> None:
        self.recognizer = make_recognizer()
        # Прогреваем Piper сейчас, а не на первом ходе пациента.
        synthesize("Здравствуйте.")
        self.facts = ""
        self.sessions: dict[str, Session] = {}
        self.turns: dict[str, dict] = {}
        self.audio: dict[str, bytes] = {}

    async def start(self) -> None:
        """При старте берём сведения о клинике из GET /clinic."""
        info = await clinic.get_clinic()
        self.facts = (
            f"Клиника: {info.get('name', '')}. "
            f"Сегодня: {info.get('today', '')}. "
            f"Режим работы: {info.get('hours', '')}."
        )

    def _session(self, session_id: str) -> Session:
        return self.sessions.setdefault(session_id, Session())

    async def _generated(self, transcript: str) -> tuple[str, int]:
        """Пока единственная проверка выбора ответа: всегда LLM."""
        text, tokens = await asyncio.to_thread(llm.answer, transcript, self.facts)
        return text, tokens

    async def turn(self, session_id: str, wav: bytes) -> tuple[dict, dict]:
        started = time.perf_counter()
        latency: dict[str, int] = {}

        t0 = time.perf_counter()
        transcript = await asyncio.to_thread(self.recognizer.transcribe, wav)
        latency["asr"] = round((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        text, llm_tokens = await self._generated(transcript)
        latency["llm"] = round((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        tts_text = normalize(text)
        audio_wav = await asyncio.to_thread(synthesize, tts_text)
        latency["tts"] = round((time.perf_counter() - t0) * 1000)
        latency["total"] = round((time.perf_counter() - started) * 1000)

        turn_id = uuid.uuid4().hex
        audio_name = f"{turn_id}.wav"
        self.audio[audio_name] = audio_wav
        audio_url = f"/audio/{audio_name}"

        log = {
            "turn_id": turn_id,
            "session_id": session_id,
            "transcript": transcript,
            "source": "generated",
            "text": text,
            "tts_text": tts_text,
            "llm_calls": 1,
            "llm_tokens": llm_tokens,
            "tts_calls": 1,
            "latency_ms": latency,
        }
        self.turns[turn_id] = log
        self._session(session_id).messages.append(
            {
                "kind": "reply",
                "text": text,
                "audio_url": audio_url,
                "at": time.time(),
            }
        )

        body = {
            "turn_id": turn_id,
            "session_id": session_id,
            "source": "generated",
            "text": text,
            "audio_url": audio_url,
        }
        return body, log

    def get_turn(self, turn_id: str) -> dict | None:
        return self.turns.get(turn_id)

    def get_messages(self, session_id: str) -> list[dict]:
        session = self.sessions.get(session_id)
        return list(session.messages) if session else []

    def get_audio(self, name: str) -> bytes | None:
        return self.audio.get(name)
