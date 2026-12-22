"""Голосовой ход: распознать речь, выбрать ответ, озвучить, записать в журнал."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from datetime import time as clock_time

import httpx

from voice import actions, clinic, llm
from voice.asr import make_recognizer
from voice.catalog import Catalog, Match
from voice.normalize import MONTHS_GEN, normalize
from voice.slots import Slots
from voice.slots import parse as parse_slots
from voice.tts import synthesize


@dataclass
class PendingAction:
    kind: str
    doctor_id: str
    doctor_name: str
    start: datetime
    idempotency_key: str
    appointment_id: str | None = None
    confirmed: bool = False


@dataclass
class BookingDraft:
    action: str = "book"
    doctor_id: str | None = None
    day: date | None = None
    at: clock_time | None = None
    pain: bool = False
    doctor_asks: int = 0


@dataclass
class Session:
    messages: list[dict] = field(default_factory=list)
    pending: PendingAction | None = None
    draft: BookingDraft | None = None
    # Номер последней просьбы: по нему отбрасываем результат устаревшего поиска.
    request: int = 0
    # Просьба, пришедшая во время оформления, ждёт его конца и видит свежие записи.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def new_request(self) -> int:
        """Новая просьба снимает прежнее предложение: «да» относится только к ней."""
        self.pending = None
        self.request += 1
        return self.request


class Assistant:
    def __init__(self) -> None:
        self.recognizer = make_recognizer()
        # Каталог заготовок и их аудио считаем один раз при старте:
        # в ходе типовой вопрос отвечаем без LLM и без синтеза.
        self.catalog = Catalog()
        self.template_audio: dict[str, bytes] = {}
        self.template_text: dict[str, str] = {}
        for item in self.catalog.items:
            if item.answer is None:
                continue
            normalized = normalize(item.answer)
            self.template_text[item.id] = normalized
            self.template_audio[item.id] = synthesize(normalized)
        # Короткие служебные реплики тоже синтезируем один раз при старте.
        self._canned: dict[str, tuple[str, str, bytes]] = {}
        for key, phrase in (
            ("checking", "Сейчас проверю расписание."),
            ("confirm_yes", "Хорошо, оформляю."),
            ("no_book", "Хорошо, не записываю."),
            ("no_cancel", "Хорошо, запись остаётся."),
            ("no_reschedule", "Хорошо, не переношу."),
            (
                "confirm_running",
                "Уже выполняю. Дождитесь результата: если передумали, "
                "запись можно будет изменить.",
            ),
            ("confirm_nothing", "Сейчас нет действия, которое нужно подтвердить."),
            (
                "confirm_clarify",
                "Не расслышал. Скажите, пожалуйста, «да, записывайте» или «нет».",
            ),
            ("ask_complaint", "Что вас беспокоит? Я подберу врача и время."),
            ("ask_date", "На какой день и время вас записать?"),
            ("ask_new_date", "На какой день и время перенести запись?"),
            (
                "ask_bad_date",
                "Не удалось разобрать дату. Назовите, пожалуйста, другой день.",
            ),
        ):
            normalized = normalize(phrase)
            self._canned[key] = (phrase, normalized, synthesize(normalized))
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

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _doctors_list_phrase(self) -> str:
        names = [
            f"{doc.get('specialty', '')} {doc.get('surname', '')}".strip()
            for doc in self.doctors
        ]
        listed = ", ".join(names)
        return f"У нас принимают: {listed}. К кому вас записать?"

    async def _push_background(
        self,
        session_id: str,
        text: str,
        *,
        request: int | None = None,
        pending: PendingAction | None = None,
        draft: BookingDraft | None = None,
    ) -> None:
        """Фоновое сообщение; предложение начинает ждать «да» вместе с ним."""
        tts_text = normalize(text)
        audio_wav = await asyncio.to_thread(synthesize, tts_text)
        session = self._session(session_id)
        if request is not None:
            if request != session.request:
                return
            session.pending = pending
            session.draft = draft
        message_id = uuid.uuid4().hex
        audio_name = f"{message_id}.wav"
        self.audio[audio_name] = audio_wav
        session.messages.append(
            {
                "kind": "background",
                "turn_id": message_id,
                "text": text,
                "tts_text": tts_text,
                "audio_url": f"/audio/{audio_name}",
                "at": time.time(),
            }
        )

    async def _generated(self, transcript: str) -> tuple[str, int]:
        """Пока единственная проверка выбора ответа: всегда LLM."""
        text, tokens = await asyncio.to_thread(llm.answer, transcript, self.facts)
        return text, tokens

    async def _offer_slot(
        self, session_id: str, slots: Slots, request: int, *, search_week: bool = False
    ) -> None:
        """Фоновая задача: свободное время врача и предложение отдельным сообщением."""
        pending: PendingAction | None = None
        draft: BookingDraft | None = None
        doctor = next(
            (item for item in self.doctors if item.get("id") == slots.doctor_id), None
        )
        doctor_name = doctor["name"] if doctor else (slots.doctor_id or "")
        chosen: datetime | None = None
        try:
            if search_week:
                for offset in range(7):
                    candidate_day = slots.day + timedelta(days=offset)
                    free = await clinic.get_free_slots(slots.doctor_id, candidate_day)
                    if free:
                        chosen = free[0]
                        break
            else:
                free = await clinic.get_free_slots(slots.doctor_id, slots.day)
                if free:
                    if slots.at is not None:
                        wanted = datetime.combine(slots.day, slots.at)
                        chosen = min(
                            free, key=lambda start: abs((start - wanted).total_seconds())
                        )
                    else:
                        chosen = free[0]
        except Exception:  # noqa: BLE001 - пациенту всё равно нужен ответ в фоне
            text = "Не удалось проверить расписание. Попробуйте, пожалуйста, позже."
        else:
            if chosen is None:
                # Просим другой день, поэтому врача и время помним.
                draft = BookingDraft(doctor_id=slots.doctor_id, at=slots.at)
                if search_week:
                    text = (
                        "На ближайшую неделю свободного времени нет. "
                        "Назовите, пожалуйста, другой день."
                    )
                else:
                    day_text = f"{slots.day.day} {MONTHS_GEN[slots.day.month - 1]}"
                    text = (
                        f"На {day_text} свободного времени нет. "
                        "Назовите, пожалуйста, другой день."
                    )
            else:
                day_text = f"{chosen.day} {MONTHS_GEN[chosen.month - 1]}"
                pending = PendingAction(
                    kind="book",
                    doctor_id=slots.doctor_id,
                    doctor_name=doctor_name,
                    start=chosen,
                    idempotency_key=uuid.uuid4().hex,
                )
                text = (
                    f"{doctor_name}, {day_text} в {chosen:%H:%M}. "
                    "Записать вас? Скажите «да, записывайте» или «нет»."
                )
        await self._push_background(
            session_id, text, request=request, pending=pending, draft=draft
        )

    def _doctor_name(self, doctor_id: str | None) -> str:
        doctor = next((item for item in self.doctors if item.get("id") == doctor_id), None)
        return doctor["name"] if doctor else (doctor_id or "")

    async def _prepare_cancel(self, session_id: str, request: int) -> None:
        """Фоновая задача: найти последнюю запись пациента и спросить подтверждение."""
        pending: PendingAction | None = None
        try:
            async with self._session(session_id).lock:
                records = await clinic.list_appointments(session_id)
        except Exception:  # noqa: BLE001 - сообщаем пациенту, не молчим
            text = "Не удалось проверить ваши записи. Попробуйте, пожалуйста, позже."
        else:
            if not records:
                text = "У вас нет активных записей."
            else:
                record = records[-1]
                start = datetime.fromisoformat(record["start"])
                doctor_name = self._doctor_name(record["doctor_id"])
                day_text = f"{start.day} {MONTHS_GEN[start.month - 1]}"
                pending = PendingAction(
                    kind="cancel",
                    doctor_id=record["doctor_id"],
                    doctor_name=doctor_name,
                    start=start,
                    idempotency_key=uuid.uuid4().hex,
                    appointment_id=record["id"],
                )
                text = (
                    f"{doctor_name}, {day_text} в {start:%H:%M}. "
                    "Отменить запись? Скажите «да, отменяйте» или «нет»."
                )
        await self._push_background(session_id, text, request=request, pending=pending)

    async def _prepare_reschedule(
        self, session_id: str, day: date, at: clock_time | None, request: int
    ) -> None:
        """Фоновая задача: найти последнюю запись и предложить новое время у того же врача."""
        pending: PendingAction | None = None
        draft: BookingDraft | None = None
        day_text = f"{day.day} {MONTHS_GEN[day.month - 1]}"
        try:
            async with self._session(session_id).lock:
                records = await clinic.list_appointments(session_id)
            if not records:
                await self._push_background(
                    session_id, "У вас нет активных записей.", request=request
                )
                return
            record = records[-1]
            doctor_id = record["doctor_id"]
            doctor_name = self._doctor_name(doctor_id)
            free = await clinic.get_free_slots(doctor_id, day)
        except Exception:  # noqa: BLE001 - сообщаем пациенту, не молчим
            text = "Не удалось проверить расписание. Попробуйте, пожалуйста, позже."
        else:
            if not free:
                draft = BookingDraft(action="reschedule", at=at)
                text = (
                    f"На {day_text} свободного времени нет. "
                    "Назовите, пожалуйста, другой день."
                )
            else:
                if at is not None:
                    wanted = datetime.combine(day, at)
                    chosen = min(
                        free, key=lambda start: abs((start - wanted).total_seconds())
                    )
                else:
                    chosen = free[0]
                pending = PendingAction(
                    kind="reschedule",
                    doctor_id=doctor_id,
                    doctor_name=doctor_name,
                    start=chosen,
                    idempotency_key=uuid.uuid4().hex,
                    appointment_id=record["id"],
                )
                text = (
                    f"{doctor_name}, {day_text} в {chosen:%H:%M}. "
                    "Перенести запись? Скажите «да, записывайте» или «нет»."
                )
        await self._push_background(
            session_id, text, request=request, pending=pending, draft=draft
        )

    async def _execute_pending(self, session_id: str, pending: PendingAction) -> None:
        """Фоновая задача: выполнить подтверждённое действие (запись, перенос, отмена)."""
        session = self._session(session_id)
        day_text = f"{pending.start.day} {MONTHS_GEN[pending.start.month - 1]}"
        async with session.lock:
            try:
                if pending.kind == "cancel":
                    try:
                        await clinic.cancel_appointment(pending.appointment_id or "")
                    except httpx.HTTPStatusError as error:
                        if error.response.status_code != 404:
                            raise
                    text = "Готово! Запись отменена."
                elif pending.kind == "reschedule":
                    await clinic.reschedule_appointment(
                        pending.appointment_id or "", pending.start
                    )
                    text = (
                        f"Готово! Запись перенесена: {pending.doctor_name}, "
                        f"{day_text} в {pending.start:%H:%M}."
                    )
                else:
                    await clinic.create_appointment(
                        patient=session_id,
                        doctor_id=pending.doctor_id,
                        start=pending.start,
                        idempotency_key=pending.idempotency_key,
                    )
                    text = (
                        f"Готово! Вы записаны: {pending.doctor_name}, "
                        f"{day_text} в {pending.start:%H:%M}."
                    )
            except Exception:  # noqa: BLE001 - сообщаем пациенту о сбое, не молчим
                text = "Не удалось выполнить действие. Попробуйте, пожалуйста, ещё раз."
            finally:
                if session.pending is pending:
                    session.pending = None
            await self._push_background(session_id, text)

    async def _synthesize_live(self, text: str) -> tuple[str, bytes, int]:
        t0 = time.perf_counter()
        tts_text = normalize(text)
        audio_wav = await asyncio.to_thread(synthesize, tts_text)
        return tts_text, audio_wav, round((time.perf_counter() - t0) * 1000)

    async def turn(self, session_id: str, wav: bytes) -> tuple[dict, dict]:
        started = time.perf_counter()
        latency: dict[str, int] = {}

        t0 = time.perf_counter()
        transcript = await asyncio.to_thread(self.recognizer.transcribe, wav)
        latency["asr"] = round((time.perf_counter() - t0) * 1000)

        session = self._session(session_id)
        llm_calls = 0
        llm_tokens = 0
        tts_calls = 0
        score: float | None = None
        latency["llm"] = 0
        latency["tts"] = 0

        # 1. Ожидающее действие и подтверждение проверяем первыми.
        t0 = time.perf_counter()
        reply = actions.confirmation(transcript)
        action = actions.detect(transcript)
        words = re.findall(r"[^\W_]+", transcript.lower(), flags=re.UNICODE)
        if reply == "no" and action is not None and "не" not in words:
            # «Нет, лучше запишите к Иванову»: это уже новая просьба, а не только отказ.
            reply = None
        pending = session.pending
        handled = True

        if reply == "yes" and pending is not None:
            source = "action"
            text, tts_text, audio_wav = self._canned["confirm_yes"]
            if not pending.confirmed:
                pending.confirmed = True
                self._spawn(self._execute_pending(session_id, pending))
        elif reply == "no" and pending is not None and pending.confirmed:
            source = "clarify"
            text, tts_text, audio_wav = self._canned["confirm_running"]
        elif reply == "no" and (pending is not None or session.draft is not None):
            kind = pending.kind if pending is not None else session.draft.action
            session.pending = None
            session.draft = None
            source = "action"
            text, tts_text, audio_wav = self._canned[f"no_{kind}"]
        elif reply is not None:
            source = "clarify"
            text, tts_text, audio_wav = self._canned["confirm_nothing"]
        elif pending is not None and action is None and len(words) <= 2:
            source = "clarify"
            text, tts_text, audio_wav = self._canned["confirm_clarify"]
        else:
            handled = False

        if handled:
            latency["route"] = round((time.perf_counter() - t0) * 1000)
        else:
            # 2. Действие и черновик просьбы проверяем до заготовок.
            draft = session.draft
            kind = action or (draft.action if draft is not None else None)
            parsed = Slots()
            match: Match | None = None
            if kind in ("book", "reschedule") and self.today is not None:
                parsed = parse_slots(
                    transcript, self.doctors, self.today, use_complaints=kind == "book"
                )
                if action is None and parsed == Slots():
                    # Реплика ничего не добавила к черновику: возможно, это типовой вопрос.
                    match = await asyncio.to_thread(self.catalog.match, transcript)
                    if match.item is not None:
                        kind = None
            request = session.new_request() if kind is not None else session.request

            if kind == "cancel":
                session.draft = None
                latency["route"] = round((time.perf_counter() - t0) * 1000)
                source = "action"
                text, tts_text, audio_wav = self._canned["checking"]
                self._spawn(self._prepare_cancel(session_id, request))
            elif kind == "reschedule" and self.today is not None:
                if draft is None or draft.action != "reschedule":
                    draft = BookingDraft(action="reschedule")
                if parsed.day:
                    draft.day = parsed.day
                if parsed.at:
                    draft.at = parsed.at
                latency["route"] = round((time.perf_counter() - t0) * 1000)
                if draft.day is None:
                    session.draft = draft
                    source = "clarify"
                    key = "ask_bad_date" if parsed.bad_date else "ask_new_date"
                    text, tts_text, audio_wav = self._canned[key]
                else:
                    session.draft = None
                    source = "action"
                    text, tts_text, audio_wav = self._canned["checking"]
                    self._spawn(
                        self._prepare_reschedule(session_id, draft.day, draft.at, request)
                    )
            elif kind == "book" and self.today is not None:
                if draft is None or draft.action != "book":
                    draft = BookingDraft()
                session.draft = draft
                if parsed.doctor_id:
                    draft.doctor_id = parsed.doctor_id
                if parsed.day:
                    draft.day = parsed.day
                if parsed.at:
                    draft.at = parsed.at
                if parsed.pain:
                    draft.pain = True
                latency["route"] = round((time.perf_counter() - t0) * 1000)

                if draft.doctor_id is None:
                    source = "clarify"
                    draft.doctor_asks += 1
                    if draft.doctor_asks == 1:
                        text, tts_text, audio_wav = self._canned["ask_complaint"]
                    else:
                        text = self._doctors_list_phrase()
                        tts_text, audio_wav, latency["tts"] = await self._synthesize_live(
                            text
                        )
                        tts_calls = 1
                elif draft.day is None and not draft.pain:
                    source = "clarify"
                    if parsed.specialty_by_complaint:
                        text = (
                            f"С этим поможет {parsed.specialty_by_complaint}. "
                            "На какой день вас записать?"
                        )
                        tts_text, audio_wav, latency["tts"] = await self._synthesize_live(
                            text
                        )
                        tts_calls = 1
                    elif parsed.bad_date:
                        text, tts_text, audio_wav = self._canned["ask_bad_date"]
                    else:
                        text, tts_text, audio_wav = self._canned["ask_date"]
                else:
                    source = "action"
                    search_week = draft.day is None and draft.pain
                    slots_to_book = Slots(
                        doctor_id=draft.doctor_id,
                        day=draft.day or self.today,
                        at=draft.at,
                        pain=draft.pain,
                    )
                    session.draft = None
                    if parsed.specialty_by_complaint:
                        text = (
                            f"С этим поможет {parsed.specialty_by_complaint}. "
                            "Сейчас проверю расписание."
                        )
                        tts_text, audio_wav, latency["tts"] = await self._synthesize_live(
                            text
                        )
                        tts_calls = 1
                    else:
                        text, tts_text, audio_wav = self._canned["checking"]
                    self._spawn(
                        self._offer_slot(
                            session_id, slots_to_book, request, search_week=search_week
                        )
                    )
            else:
                # 3. Заготовки по смыслу, LLM всегда последняя.
                if match is None:
                    match = await asyncio.to_thread(self.catalog.match, transcript)
                score = match.score
                latency["route"] = round((time.perf_counter() - t0) * 1000)

                if match.item is not None:
                    source = "template"
                    text = match.item.answer
                    tts_text = self.template_text[match.item.id]
                    audio_wav = self.template_audio[match.item.id]
                else:
                    source = "generated"
                    t0 = time.perf_counter()
                    text, llm_tokens = await self._generated(transcript)
                    latency["llm"] = round((time.perf_counter() - t0) * 1000)
                    llm_calls = 1

                    tts_text, audio_wav, latency["tts"] = await self._synthesize_live(
                        text
                    )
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
        session.messages.append(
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
