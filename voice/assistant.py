"""Голосовой ход: распознать речь, выбрать ответ, озвучить, записать в журнал."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime

from voice import actions, clinic, llm
from voice.asr import make_recognizer
from voice.catalog import Catalog
from voice.normalize import MONTHS_GEN, normalize
from voice.slots import Slots
from voice.slots import parse as parse_slots
from voice.tts import synthesize


@dataclass
class Session:
    messages: list[dict] = field(default_factory=list)


class Assistant:
    def __init__(self) -> None:
        self.recognizer = make_recognizer()
        # Каталог заготовок и их аудио считаем один раз при старте:
        # в ходе типовой вопрос отвечаем без LLM и без синтеза.
        self.catalog = Catalog()
        self.template_audio: dict[str, bytes] = {}
        self.template_text: dict[str, str] = {}
        for item in self.catalog.items:
            normalized = normalize(item.answer)
            self.template_text[item.id] = normalized
            self.template_audio[item.id] = synthesize(normalized)
        # Подтверждение приёма просьбы о записи тоже синтезируем при старте.
        self.action_text = normalize("Сейчас проверю расписание.")
        self.action_audio = synthesize(self.action_text)
        self.facts = ""
        self.doctors: list[dict] = []
        self.today: date | None = None
        self.sessions: dict[str, Session] = {}
        self.turns: dict[str, dict] = {}
        self.audio: dict[str, bytes] = {}
        # Ссылки на фоновые задачи держим здесь, иначе сборщик мусора
        # может уничтожить задачу до завершения.
        self._background_tasks: set = set()

    async def start(self) -> None:
        """При старте берём сведения о клинике из GET /clinic и список врачей."""
        info = await clinic.get_clinic()
        self.facts = (
            f"Клиника: {info.get('name', '')}. "
            f"Сегодня: {info.get('today', '')}. "
            f"Режим работы: {info.get('hours', '')}."
        )
        raw_today = info.get("today", "")
        try:
            self.today = date.fromisoformat(raw_today)
        except ValueError:
            self.today = None
        self.doctors = await clinic.get_doctors()

    def _session(self, session_id: str) -> Session:
        return self.sessions.setdefault(session_id, Session())

    async def _generated(self, transcript: str) -> tuple[str, int]:
        """Пока единственная проверка выбора ответа: всегда LLM."""
        text, tokens = await asyncio.to_thread(llm.answer, transcript, self.facts)
        return text, tokens

    async def _offer_slot(self, session_id: str, slots: Slots) -> None:
        """Фоновая задача: свободное время врача и предложение отдельным сообщением."""
        doctor = next(
            (item for item in self.doctors if item.get("id") == slots.doctor_id), None
        )
        doctor_name = doctor["name"] if doctor else (slots.doctor_id or "")
        day_text = f"{slots.day.day} {MONTHS_GEN[slots.day.month - 1]}"
        try:
            free = await clinic.get_free_slots(slots.doctor_id, slots.day)
        except Exception:  # noqa: BLE001 - пациенту всё равно нужен ответ в фоне
            free = []
            text = "Не удалось проверить расписание. Попробуйте, пожалуйста, позже."
        else:
            if not free:
                text = (
                    f"На {day_text} свободного времени нет. "
                    "Назовите, пожалуйста, другой день."
                )
            else:
                if slots.at is not None:
                    wanted = datetime.combine(slots.day, slots.at)
                    chosen = min(free, key=lambda start: abs((start - wanted).total_seconds()))
                else:
                    chosen = free[0]
                text = (
                    f"{doctor_name}, {day_text} в {chosen:%H:%M}. "
                    "Записать вас? Скажите «да, записывайте» или «нет»."
                )

        tts_text = normalize(text)
        audio_wav = await asyncio.to_thread(synthesize, tts_text)
        message_id = uuid.uuid4().hex
        audio_name = f"{message_id}.wav"
        self.audio[audio_name] = audio_wav
        self._session(session_id).messages.append(
            {
                "kind": "background",
                "turn_id": message_id,
                "text": text,
                "tts_text": tts_text,
                "audio_url": f"/audio/{audio_name}",
                "at": time.time(),
            }
        )

    async def turn(self, session_id: str, wav: bytes) -> tuple[dict, dict]:
        started = time.perf_counter()
        latency: dict[str, int] = {}

        t0 = time.perf_counter()
        transcript = await asyncio.to_thread(self.recognizer.transcribe, wav)
        latency["asr"] = round((time.perf_counter() - t0) * 1000)

        # Действие проверяем до заготовок: эмбеддинги путают просьбу о записи
        # с типовым вопросом. Неполная просьба уходит в обычный ход ниже.
        t0 = time.perf_counter()
        action = actions.detect(transcript)
        slots = Slots()
        if action == "book" and self.today is not None:
            slots = parse_slots(transcript, self.doctors, self.today)
        latency["route"] = round((time.perf_counter() - t0) * 1000)

        llm_calls = 0
        llm_tokens = 0
        tts_calls = 0
        score: float | None = None

        if action == "book" and slots.doctor_id and slots.day:
            latency["llm"] = 0
            latency["tts"] = 0
            source = "action"
            text = "Сейчас проверю расписание."
            tts_text = self.action_text
            audio_wav = self.action_audio
            task = asyncio.create_task(self._offer_slot(session_id, slots))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        else:
            # Выбор ответа: сначала заготовки по смыслу, LLM всегда последняя.
            t0 = time.perf_counter()
            item, score = self.catalog.scores([transcript])[0]
            latency["route"] = round((time.perf_counter() - t0) * 1000)
            latency["llm"] = 0
            latency["tts"] = 0

            if score >= self.catalog.threshold:
                source = "template"
                text = item.answer
                tts_text = self.template_text[item.id]
                audio_wav = self.template_audio[item.id]
            else:
                source = "generated"
                t0 = time.perf_counter()
                text, llm_tokens = await self._generated(transcript)
                latency["llm"] = round((time.perf_counter() - t0) * 1000)
                llm_calls = 1

                t0 = time.perf_counter()
                tts_text = normalize(text)
                audio_wav = await asyncio.to_thread(synthesize, tts_text)
                latency["tts"] = round((time.perf_counter() - t0) * 1000)
                tts_calls = 1

        latency["total"] = round((time.perf_counter() - started) * 1000)

        turn_id = uuid.uuid4().hex
        audio_name = f"{turn_id}.wav"
        self.audio[audio_name] = audio_wav
        audio_url = f"/audio/{audio_name}"

        log = {
            "turn_id": turn_id,
            "session_id": session_id,
            "transcript": transcript,
            "source": source,
            "score": score,
            "text": text,
            "tts_text": tts_text,
            "llm_calls": llm_calls,
            "llm_tokens": llm_tokens,
            "tts_calls": tts_calls,
            "latency_ms": latency,
        }
        self.turns[turn_id] = log
        self._session(session_id).messages.append(
            {
                "kind": "reply",
                "turn_id": turn_id,
                "text": text,
                "audio_url": audio_url,
                "at": time.time(),
            }
        )

        body = {
            "turn_id": turn_id,
            "session_id": session_id,
            "source": source,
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
