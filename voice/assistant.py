"""Голосовой ход: распознать речь, выбрать ответ, озвучить, записать в журнал."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from datetime import time as clock_time

import httpx

from voice import actions, clinic, llm
from voice.asr import make_recognizer
from voice.catalog import Catalog, Match
from voice.normalize import MONTHS_GEN, normalize
from voice.slots import Slots, is_complaint, is_slot_reply
from voice.slots import parse as parse_slots
from voice.tts import synthesize

logger = logging.getLogger(__name__)

# Короткие реплики, которые синтезируем один раз при старте.
PHRASES = {
    "checking": "Сейчас проверю расписание.",
    "confirm_yes": "Хорошо, оформляю.",
    "confirm_running": (
        "Уже выполняю. Дождитесь результата: если передумали, запись можно будет изменить."
    ),
    "confirm_nothing": "Сейчас нет действия, которое нужно подтвердить.",
    "confirm_clarify": "Не понял вас. Скажите, пожалуйста, «да» или «нет».",
    "offer_interrupted": "Не понял вас. Если хотите продолжить, уточните просьбу.",
    "no_action": "Хорошо, ничего не меняю.",
    "uncertain": (
        "Не удалось подтвердить результат в клинике. "
        "Не повторяйте запись, пожалуйста, уточните у администратора."
    ),
    "audio_failed": "Озвучить ответ не удалось. Пожалуйста, прочитайте текст на экране.",
    "offer_audio_failed": "Озвучить предложение не удалось. Пожалуйста, повторите просьбу.",
    "no_book": "Хорошо, не записываю.",
    "no_cancel": "Хорошо, запись остаётся.",
    "no_reschedule": "Хорошо, не переношу.",
    "ask_complaint": "Что вас беспокоит? Я подберу врача и время.",
    "ask_date": "На какой день и время вас записать?",
    "ask_new_date": "На какой день и время перенести запись?",
    "ask_bad_date": "Дата неверная или уже прошла. Назовите, пожалуйста, другой день.",
    "ask_bad_time": "Не удалось разобрать время. Назовите, пожалуйста, часы и минуты.",
    "unknown": "Точную информацию уточнит администратор клиники.",
    "question_failed": "Не удалось получить ответ. Попробуйте, пожалуйста, позже.",
}

OFFER_QUESTIONS = {
    "book": "Записать вас? Скажите «да, записывайте» или «нет».",
    "reschedule": "Перенести запись? Скажите «да, записывайте» или «нет».",
    "cancel": "Отменить запись? Скажите «да, отменяйте» или «нет».",
}

# Какая просьба внутри «да» не противоречит предложению: «да, отменяйте»
# в ответ на «Записать вас?» согласием не считается.
SAME_REQUEST = {
    "book": (None, "book"),
    "reschedule": (None, "book", "reschedule"),
    "cancel": (None, "cancel"),
}
# Если подтверждать нечего, об этом говорим только на явный ответ,
# а не на «хорошо, спасибо» в конце разговора.
DIRECT_ANSWERS = ("да", "нет", "не", "подтверждаю", "записывайте", "согласен", "согласна")

OTHER_DAY_RE = re.compile(r"\bдруг\w+\s+(?:день|дату|число)\b")
OTHER_TIME_RE = re.compile(r"\bдруго\w+\s+время\b")

NO_RECORDS = "У вас нет активных записей."
SCHEDULE_FAILED = "Не удалось проверить расписание. Попробуйте, пожалуйста, позже."


def day_phrase(day: date) -> str:
    return f"{day.day} {MONTHS_GEN[day.month - 1]}"


def no_free_time(when: str) -> str:
    return f"На {when} свободного времени нет. Назовите, пожалуйста, другой день."


def nearest(free: list[datetime], at: clock_time | None) -> datetime:
    """Свободное время, ближайшее к названному, без него - первое."""
    if at is None:
        return free[0]
    return min(free, key=lambda start: abs(start - datetime.combine(start.date(), at)))


@dataclass
class PendingAction:
    kind: str
    doctor_id: str
    doctor_name: str
    start: datetime
    idempotency_key: str = field(default_factory=lambda: uuid.uuid4().hex)
    appointment_id: str | None = None
    confirmed: bool = False
    include_year: bool = False

    @property
    def summary(self) -> str:
        day = self.start.strftime("%d.%m.%Y") if self.include_year else day_phrase(self.start)
        return f"{self.doctor_name}, {day} в {self.start:%H:%M}"


@dataclass
class BookingDraft:
    action: str = "book"
    doctor_id: str | None = None
    day: date | None = None
    at: clock_time | None = None
    pain: bool = False
    doctor_asks: int = 0
    needs_date_correction: bool = False
    needs_time_correction: bool = False

    def merge(self, slots: Slots) -> None:
        """Новое значение заменяет старое, пустое не стирает известное."""
        self.doctor_id = slots.doctor_id or self.doctor_id
        self.day = None if slots.bad_date else slots.day or self.day
        self.at = None if slots.bad_time else slots.at or self.at
        self.pain = slots.pain or self.pain
        if slots.bad_date:
            self.needs_date_correction = True
        elif slots.day is not None:
            self.needs_date_correction = False
        if slots.bad_time:
            self.needs_time_correction = True
        elif slots.at is not None:
            self.needs_time_correction = False


@dataclass
class Session:
    messages: list[dict] = field(default_factory=list)
    pending: PendingAction | None = None
    draft: BookingDraft | None = None
    # Номер последней просьбы: по нему отбрасываем результат устаревшего поиска.
    request: int = 0
    searching: bool = False
    uncertain: PendingAction | None = None
    # Просьба, пришедшая во время оформления, ждёт его конца и видит свежие записи.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def new_request(self) -> int:
        """Новая просьба снимает прежнее предложение: «да» относится только к ней."""
        self.pending = None
        self.searching = False
        self.request += 1
        return self.request


@dataclass(frozen=True)
class Speech:
    """Реплика ассистента: текст для пациента, текст для синтеза и аудио."""

    text: str
    tts_text: str
    audio: bytes


@dataclass
class Reply:
    """Выбранный ответ и то, чего он стоил."""

    source: str
    speech: Speech
    score: float | None = None
    llm_calls: int = 0
    llm_tokens: int = 0
    llm_ms: int = 0
    tts_calls: int = 0
    tts_ms: int = 0


def make_speech(text: str) -> Speech:
    tts_text = normalize(text)
    return Speech(text, tts_text, synthesize(tts_text))


def elapsed_ms(since: float) -> int:
    return round((time.perf_counter() - since) * 1000)


class Assistant:
    def __init__(self) -> None:
        self.recognizer = make_recognizer()
        # Аудио заготовок и служебных реплик считаем один раз при старте:
        # в ходе они отвечают без LLM и без синтеза.
        self.catalog = Catalog()
        self._templates = {
            item.id: make_speech(item.answer)
            for item in self.catalog.items
            if item.answer is not None
        }
        self._canned = {key: make_speech(phrase) for key, phrase in PHRASES.items()}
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
            f"Клиника: {info.get('name', '')}.\n"
            f"Сегодня: {info.get('today', '')}.\n"
            f"Режим работы: {info.get('hours', '')}."
        )
        try:
            self.today = date.fromisoformat(info.get("today", ""))
        except ValueError:
            self.today = None
        self.doctors = await clinic.get_doctors()
        # Не просим модель выдумывать факты, которых нет в моке или каталоге.
        answers = [item.answer for item in self.catalog.items if item.answer is not None]
        doctors = [f"{doc['name']}, {doc['specialty']}" for doc in self.doctors]
        self.facts += "\nВрачи: " + "; ".join(doctors) + ".\n" + "\n".join(answers)

    # --- ход

    async def turn(self, session_id: str, wav: bytes) -> tuple[dict, dict]:
        session = self._session(session_id)
        offered = session.pending
        async with session.turn_lock:
            return await self._turn(session_id, wav, offered)

    async def _turn(
        self, session_id: str, wav: bytes, offered: PendingAction | None
    ) -> tuple[dict, dict]:
        started = time.perf_counter()
        transcript = await asyncio.to_thread(self.recognizer.transcribe, wav)
        asr_ms = elapsed_ms(started)

        chosen_at = time.perf_counter()
        reply = await self._choose_reply(session_id, transcript, offered)
        route_ms = max(0, elapsed_ms(chosen_at) - reply.llm_ms - reply.tts_ms)

        turn_id = uuid.uuid4().hex
        body = {
            "turn_id": turn_id,
            "session_id": session_id,
            "source": reply.source,
            "text": reply.speech.text,
            "audio_url": self._store_audio(turn_id, reply.speech.audio),
        }
        log = {
            "turn_id": turn_id,
            "session_id": session_id,
            "transcript": transcript,
            "source": reply.source,
            "score": reply.score,
            "text": reply.speech.text,
            "tts_text": reply.speech.tts_text,
            "llm_calls": reply.llm_calls,
            "llm_tokens": reply.llm_tokens,
            "tts_calls": reply.tts_calls,
            "latency_ms": {
                "asr": asr_ms,
                "llm": reply.llm_ms,
                "tts": reply.tts_ms,
                "route": route_ms,
                "total": elapsed_ms(started),
            },
        }
        self.turns[turn_id] = log
        self._session(session_id).messages.append(
            {
                "kind": "reply",
                "turn_id": turn_id,
                "text": body["text"],
                "audio_url": body["audio_url"],
                "at": time.time(),
            }
        )
        return body, log

    async def _choose_reply(
        self, session_id: str, transcript: str, offered: PendingAction | None
    ) -> Reply:
        """Цепочка проверок: каждая либо отвечает, либо пропускает реплику дальше."""
        if actions.is_question(transcript):
            return await self._question(session_id, transcript)
        session = self._session(session_id)
        if session.uncertain is not None and (
            actions.request_kind(transcript) is not None
            or actions.confirmation(transcript) in ("yes", "partial")
        ):
            async with session.lock:
                if session.uncertain is None:
                    return self._say("clarify", "confirm_nothing")
                result = await self._reconcile_uncertain(session_id)
            if result is not None:
                return await self._say_live("action", result)
            return self._say("clarify", "uncertain")
        if actions.conflicting_commands(actions.words(transcript)):
            self._interrupt_offer(session_id)
            return self._say("clarify", "offer_interrupted")
        return (
            await self._confirmation(session_id, transcript, offered)
            or await self._action(session_id, transcript)
            or await self._question(session_id, transcript)
        )

    def _interrupt_offer(self, session_id: str) -> None:
        """Смена темы снимает любое неподтверждённое предложение и поиск."""
        session = self._session(session_id)
        pending = session.pending
        if pending is not None and pending.confirmed:
            return
        if pending is not None and pending.kind != "cancel":
            session.draft = BookingDraft(
                action=pending.kind,
                doctor_id=pending.doctor_id,
                day=pending.start.date(),
                at=pending.start.time(),
            )
        session.new_request()

    async def _confirmation(
        self, session_id: str, transcript: str, offered: PendingAction | None
    ) -> Reply | None:
        """Ответ на предложение: «да», «нет» или неразборчивая короткая реплика."""
        session = self._session(session_id)
        pending = session.pending
        answer = actions.confirmation(transcript)
        action = actions.request_kind(transcript)
        words = actions.words(transcript)

        if answer == "no" and action is not None and "лучше" in words and "не" not in words:
            # «Нет, лучше запишите к Иванову»: это уже новая просьба, а не только отказ.
            return None
        if answer in ("yes", "partial") and pending is not None and pending is not offered:
            # Пока шло распознавание, могло появиться ещё не услышанное предложение.
            return self._say("clarify", "confirm_clarify")
        if answer in ("yes", "partial") and pending is not None:
            return await self._consent(session_id, pending, transcript, answer)
        if answer == "no" and pending is not None and pending.confirmed:
            return self._say("clarify", "confirm_running")
        if answer == "no":
            # Отказ снимает также ещё не опубликованный поиск. Не нужно ждать
            # появления предложения, чтобы отказаться от него.
            kind = (
                pending.kind if pending else session.draft.action if session.draft
                else actions.detect(transcript)
            )
            session.draft = None
            session.new_request()
            return self._say("action", f"no_{kind}" if kind else "no_action")
        if answer == "yes" and pending is None and session.searching:
            return self._say("clarify", "confirm_clarify")
        if answer == "yes" and pending is None and action is not None:
            # «Да, записывайте» без предложения — начало новой записи.
            return None
        if answer == "yes":
            if words[0] in DIRECT_ANSWERS:
                return self._say("clarify", "confirm_nothing")
            return None
        if (
            pending is not None and not pending.confirmed and action is None
            and is_slot_reply(transcript, self.doctors)
        ):
            slots = parse_slots(transcript, self.doctors, self.today)
            if (
                slots.doctor_id or slots.day or slots.at or slots.bad_date or slots.bad_time
                or OTHER_DAY_RE.search(transcript.lower())
                or OTHER_TIME_RE.search(transcript.lower())
            ):
                return await self._change_offer(session_id, pending, transcript)
        if pending is not None and action is None and len(words) <= 2:
            # «Цена консультации» может прийти без знака вопроса. Сначала
            # проверяем заготовки, а непонятную реплику связывать со старым «да» нельзя.
            self._interrupt_offer(session_id)
            match = await self._match(transcript)
            if match.item is not None:
                return self._template(match)
            return self._say("clarify", "offer_interrupted")
        return None

    async def _consent(
        self, session_id: str, pending: PendingAction, transcript: str, answer: str
    ) -> Reply | None:
        """Согласие: чистое выполняем, с добавкой - меняем предложение или переспрашиваем."""
        words = actions.words(transcript)
        if pending.kind == "cancel" and actions.BOOK_COMMANDS.intersection(words):
            self._interrupt_offer(session_id)
            return self._say("clarify", "offer_interrupted")
        if actions.detect(transcript) not in SAME_REQUEST[pending.kind]:
            return None
        if answer == "yes":
            if not pending.confirmed:
                pending.confirmed = True
                self._spawn(self._execute_pending(session_id, pending))
            return self._say("action", "confirm_yes")
        if pending.confirmed or "?" in transcript:
            # «Да, а сколько это стоит?»: отвечаем на вопрос, предложение ждёт дальше.
            return None
        return await self._change_offer(session_id, pending, transcript)

    async def _change_offer(
        self, session_id: str, pending: PendingAction, transcript: str
    ) -> Reply:
        """«Да, но в другой день»: ищем заново, остальное берём из предложения."""
        lowered = transcript.lower()
        if not is_slot_reply(transcript, self.doctors):
            if (actions.AGREE | actions.FILLER).issuperset(actions.words(transcript)):
                return self._say("clarify", "confirm_clarify")
            self._interrupt_offer(session_id)
            return self._say("clarify", "offer_interrupted")
        slots = parse_slots(transcript, self.doctors, self.today)
        if pending.kind == "reschedule":
            slots.doctor_id = None  # перенос всегда к тому же врачу
        other_day = OTHER_DAY_RE.search(lowered) is not None
        other_time = OTHER_TIME_RE.search(lowered) is not None
        named = slots.doctor_id or slots.day or slots.at
        negated = "не" in actions.words(transcript)
        if pending.kind != "cancel" and (slots.bad_date or slots.bad_time):
            session = self._session(session_id)
            session.draft = BookingDraft(
                action=pending.kind, doctor_id=pending.doctor_id,
                day=None if slots.bad_date else pending.start.date(),
                at=None if slots.bad_time else pending.start.time(),
                needs_date_correction=slots.bad_date,
                needs_time_correction=slots.bad_time,
            )
            session.new_request()
            return self._say("clarify", "ask_bad_date" if slots.bad_date else "ask_bad_time")
        if pending.kind == "cancel" or negated or not (named or other_day or other_time):
            if not (actions.AGREE | actions.FILLER).issuperset(actions.words(transcript)):
                self._interrupt_offer(session_id)
                return self._say("clarify", "offer_interrupted")
            return self._say("clarify", "confirm_clarify")

        draft = BookingDraft(
            action=pending.kind,
            doctor_id=pending.doctor_id,
            day=None if other_day else pending.start.date(),
            at=None if other_time else pending.start.time(),
        )
        draft.merge(slots)
        session = self._session(session_id)
        session.draft = draft
        request = session.new_request()
        if other_time and slots.at is None:
            return self._say("clarify", "ask_date" if draft.action == "book" else "ask_new_date")
        if draft.action == "book":
            return await self._book(session_id, draft, slots, request)
        return self._reschedule(session_id, draft, slots, request)

    async def _action(self, session_id: str, transcript: str) -> Reply | None:
        """Запись, перенос или отмена, в том числе продолжение начатой просьбы."""
        session = self._session(session_id)
        action = actions.request_kind(transcript)
        draft = session.draft
        kind = action or (draft.action if draft else None)

        if kind == "cancel":
            session.draft = None
            request = session.new_request()
            session.searching = True
            self._spawn(self._prepare_cancel(session_id, request))
            return self._say("action", "checking")
        if kind is None or self.today is None:
            return None

        slots = parse_slots(
            transcript, self.doctors, self.today, use_complaints=kind == "book"
        )
        if action is None:
            complaint = is_complaint(transcript, slots)
            if not (
                (slots != Slots() and is_slot_reply(transcript, self.doctors))
                or complaint
                or (draft is not None and draft.doctor_id is None
                    and re.search(r"\bне знаю\b", transcript.lower()))
            ):
                return await self._question(session_id, transcript)
            # Жалоба не заменяет врача, которого пациент уже явно выбрал.
            if draft is not None and draft.doctor_id is not None and slots.specialty_by_complaint:
                slots.doctor_id = None
                slots.specialty_by_complaint = None

        if draft is None or draft.action != kind:
            draft = BookingDraft(action=kind)
        draft.merge(slots)
        session.draft = draft
        request = session.new_request()
        if kind == "book":
            return await self._book(session_id, draft, slots, request)
        return self._reschedule(session_id, draft, slots, request)

    async def _book(
        self, session_id: str, draft: BookingDraft, slots: Slots, request: int
    ) -> Reply:
        """Спросить недостающее или запустить поиск времени."""
        specialty = slots.specialty_by_complaint
        if draft.needs_date_correction or draft.needs_time_correction:
            return self._say(
                "clarify", "ask_bad_date" if draft.needs_date_correction else "ask_bad_time"
            )
        if draft.doctor_id is None:
            draft.doctor_asks += 1
            if draft.doctor_asks == 1:
                return self._say("clarify", "ask_complaint")
            return await self._say_live("clarify", self._doctors_list_phrase())
        if draft.day is None and not draft.pain:
            if specialty:
                return await self._say_live(
                    "clarify", f"С этим поможет {specialty}. На какой день вас записать?"
                )
            return self._say("clarify", "ask_bad_date" if slots.bad_date else "ask_date")

        if specialty:
            reply = await self._say_live(
                "action", f"С этим поможет {specialty}. {PHRASES['checking']}"
            )
        else:
            reply = self._say("action", "checking")
        self._session(session_id).searching = True
        self._spawn(self._offer_slot(session_id, replace(draft), request))
        return reply

    def _reschedule(
        self, session_id: str, draft: BookingDraft, slots: Slots, request: int
    ) -> Reply:
        """Спросить новый день или запустить поиск записи и времени."""
        if draft.needs_date_correction or draft.needs_time_correction:
            return self._say(
                "clarify", "ask_bad_date" if draft.needs_date_correction else "ask_bad_time"
            )
        if draft.day is None:
            return self._say("clarify", "ask_new_date")
        self._session(session_id).searching = True
        self._spawn(self._prepare_reschedule(session_id, draft.day, draft.at, request))
        return self._say("action", "checking")

    async def _match(self, transcript: str) -> Match:
        try:
            return await asyncio.to_thread(self.catalog.match, transcript)
        except Exception:
            logger.exception("Не удалось подобрать заготовку")
            return Match(None, 0.0)

    async def _question(self, session_id: str, transcript: str) -> Reply:
        """Типовой вопрос отвечает заготовка, остальные - LLM."""
        self._interrupt_offer(session_id)
        # В каталоге и моке нет способов оплаты. Это не вопрос ни о цене,
        # ни о режиме работы: не доверяем догадке модели или близкому совпадению.
        lowered = transcript.lower()
        if actions.PAYMENT_RE.search(lowered):
            return self._say("clarify", "unknown")
        if re.search(
            r"\b(?:режим|часы) работы\b|\bвы\b[^.!?]*\bработаете\b", lowered
        ) and "hours" in self._templates:
            return Reply("template", self._templates["hours"], score=1.0)
        if re.fullmatch(r"(?:цена|стоимость) консультации[?.! ]*", lowered):
            if "price_consultation" in self._templates:
                return Reply("template", self._templates["price_consultation"], score=1.0)
        match = await self._match(transcript)
        if match.item is not None:
            return self._template(match)
        started = time.perf_counter()
        try:
            text, tokens = await asyncio.to_thread(llm.answer, transcript, self.facts)
            if not text.strip():
                raise ValueError("Пустой ответ LLM")
        except Exception:
            logger.exception("Не удалось получить ответ LLM")
            reply = self._say("clarify", "question_failed")
            reply.llm_calls, reply.llm_ms = 1, elapsed_ms(started)
            reply.score = match.score
            return reply
        llm_ms = elapsed_ms(started)
        reply = await self._say_live("generated", text)
        reply.score = match.score
        reply.llm_calls, reply.llm_tokens, reply.llm_ms = 1, tokens, llm_ms
        return reply

    def _template(self, match: Match) -> Reply:
        return Reply("template", self._templates[match.item.id], score=match.score)

    def _say(self, source: str, key: str) -> Reply:
        return Reply(source, self._canned[key])

    async def _render_speech(self, text: str) -> tuple[Speech, bool]:
        try:
            return await asyncio.to_thread(make_speech, text), True
        except Exception:
            logger.exception("Не удалось озвучить ответ")
            fallback = self._canned["audio_failed"]
            # Текст результата не теряем даже при отказе динамического TTS.
            return Speech(text, fallback.tts_text, fallback.audio), False

    async def _say_live(self, source: str, text: str) -> Reply:
        started = time.perf_counter()
        speech, _ = await self._render_speech(text)
        return Reply(source, speech, tts_calls=1, tts_ms=elapsed_ms(started))

    # --- фоновые задачи

    async def _offer_slot(self, session_id: str, draft: BookingDraft, request: int) -> None:
        """Найти свободное время врача и предложить его.

        Без даты (пациенту больно) ищем первое свободное время на неделю вперёд.
        """
        if draft.day is not None:
            days, at, when = [draft.day], draft.at, day_phrase(draft.day)
        else:
            days = [self.today + timedelta(days=offset) for offset in range(7)]
            at, when = None, "ближайшую неделю"
        pending = next_draft = None
        try:
            for day in days:
                free = await clinic.get_free_slots(draft.doctor_id, day)
                if free:
                    pending = self._offer("book", draft.doctor_id, nearest(free, at))
                    break
        except Exception:  # пациенту всё равно нужен ответ в фоне
            text = SCHEDULE_FAILED
        else:
            if pending is None:
                # Просим другой день, поэтому врача и время помним.
                next_draft = BookingDraft(doctor_id=draft.doctor_id, at=draft.at)
                text = no_free_time(when)
            else:
                text = f"{pending.summary}. {OFFER_QUESTIONS['book']}"
        await self._push_background(
            session_id, text, request=request, pending=pending, draft=next_draft
        )

    async def _prepare_cancel(self, session_id: str, request: int) -> None:
        """Найти последнюю запись пациента и спросить подтверждение отмены."""
        pending = None
        try:
            record = await self._last_record(session_id)
        except Exception:  # сообщаем пациенту, не молчим
            text = "Не удалось проверить ваши записи. Попробуйте, пожалуйста, позже."
        else:
            if record is None:
                text = NO_RECORDS
            else:
                start = datetime.fromisoformat(record["start"])
                pending = self._offer("cancel", record["doctor_id"], start, record["id"])
                text = f"{pending.summary}. {OFFER_QUESTIONS['cancel']}"
        await self._push_background(session_id, text, request=request, pending=pending)

    async def _prepare_reschedule(
        self, session_id: str, day: date, at: clock_time | None, request: int
    ) -> None:
        """Найти последнюю запись и предложить новое время у того же врача."""
        pending = next_draft = None
        free: list[datetime] = []
        try:
            record = await self._last_record(session_id)
            if record is not None:
                free = await clinic.get_free_slots(record["doctor_id"], day)
        except Exception:  # сообщаем пациенту, не молчим
            text = SCHEDULE_FAILED
        else:
            if record is None:
                text = NO_RECORDS
            elif not free:
                next_draft = BookingDraft(action="reschedule", at=at)
                text = no_free_time(day_phrase(day))
            else:
                pending = self._offer(
                    "reschedule", record["doctor_id"], nearest(free, at), record["id"]
                )
                text = f"{pending.summary}. {OFFER_QUESTIONS['reschedule']}"
        await self._push_background(
            session_id, text, request=request, pending=pending, draft=next_draft
        )

    async def _execute_pending(self, session_id: str, pending: PendingAction) -> None:
        """Выполнить подтверждённое действие: запись, перенос или отмену."""
        session = self._session(session_id)
        async with session.lock:
            if not pending.confirmed:
                return
            if session.uncertain is not None:
                if session.pending is pending:
                    session.pending = None
                await self._push_background(session_id, PHRASES["uncertain"])
                return
            request = session.request
            try:
                text = await self._apply_with_retry(session_id, pending)
            except httpx.HTTPStatusError as error:
                if error.response.status_code == 409 and pending.kind in ("book", "reschedule"):
                    if session.pending is pending:
                        session.pending = None
                        session.searching = True
                        await self._offer_after_conflict(session_id, pending, request)
                    else:
                        await self._push_background(session_id, "Предложенное время уже занято.")
                    return
                if error.response.status_code >= 500:
                    text = await self._after_uncertain_write(session_id, pending)
                else:
                    text = "Не удалось выполнить действие. Попробуйте, пожалуйста, ещё раз."
            except Exception:
                # Ответ мог потеряться уже после изменения расписания.
                logger.exception("Не удалось подтвердить результат операции")
                text = await self._after_uncertain_write(session_id, pending)
            finally:
                if session.pending is pending:
                    session.pending = None
            await self._push_background(session_id, text)

    async def _offer_after_conflict(
        self, session_id: str, previous: PendingAction, request: int
    ) -> None:
        """Занятый слот не подтверждаем повторно: предлагаем другой с новым ключом."""
        alternative = draft = None
        try:
            day = previous.start.date()
            free = await clinic.get_free_slots(previous.doctor_id, day)
            free = [slot for slot in free if slot != previous.start]
            if free:
                alternative = self._offer(
                    previous.kind, previous.doctor_id, nearest(free, previous.start.time()),
                    previous.appointment_id,
                )
                text = (
                    f"Предложенное время уже занято. {alternative.summary}. "
                    f"{OFFER_QUESTIONS[previous.kind]}"
                )
            else:
                draft = BookingDraft(
                    action=previous.kind, doctor_id=previous.doctor_id, at=previous.start.time()
                )
                text = "Предложенное время уже занято. " + no_free_time(day_phrase(day))
        except Exception:
            text = SCHEDULE_FAILED
        published = await self._push_background(
            session_id, text, request=request, pending=alternative, draft=draft
        )
        if not published:
            await self._push_background(session_id, "Предложенное время уже занято.")

    async def _apply_with_retry(self, session_id: str, pending: PendingAction) -> str:
        """Один повтор исходной операции, не новая запись с другим ключом."""
        try:
            return await self._apply(session_id, pending)
        except httpx.HTTPStatusError as error:
            if error.response.status_code < 500:
                raise
        except httpx.TransportError:
            pass
        return await self._apply(session_id, pending)

    async def _after_uncertain_write(self, session_id: str, pending: PendingAction) -> str:
        session = self._session(session_id)
        session.uncertain = pending
        result = await self._reconcile_uncertain(session_id)
        if result is not None:
            return result
        # До сверки результата не разрешаем новую мутацию даже с другим ключом.
        if session.pending is not None and session.pending is not pending:
            session.pending.confirmed = False
        session.draft = None
        session.new_request()
        return PHRASES["uncertain"]

    async def _reconcile_uncertain(self, session_id: str) -> str | None:
        """Только чтение: проверяем, достигнут ли исходный результат операции."""
        session = self._session(session_id)
        pending = session.uncertain
        if pending is None:
            return None
        try:
            records = await clinic.list_appointments(session_id)
            if pending.kind == "cancel":
                achieved = not any(record["id"] == pending.appointment_id for record in records)
            else:
                achieved = any(
                    record["doctor_id"] == pending.doctor_id
                    and datetime.fromisoformat(record["start"]) == pending.start
                    and (pending.kind == "book" or record["id"] == pending.appointment_id)
                    for record in records
                )
        except Exception:
            logger.exception("Не удалось сверить результат операции")
            return None
        if not achieved:
            return None
        session.uncertain = None
        return self._result_phrase(pending)

    @staticmethod
    def _result_phrase(pending: PendingAction) -> str:
        if pending.kind == "cancel":
            return "Готово! Запись отменена."
        if pending.kind == "reschedule":
            return f"Готово! Запись перенесена: {pending.summary}."
        return f"Готово! Вы записаны: {pending.summary}."

    async def _apply(self, session_id: str, pending: PendingAction) -> str:
        """Меняет расписание в клинике и возвращает фразу о результате."""
        if pending.kind == "cancel":
            try:
                await clinic.cancel_appointment(pending.appointment_id)
            except httpx.HTTPStatusError as error:
                # Запись уже отменена: для пациента результат тот же.
                if error.response.status_code != 404:
                    raise
            return self._result_phrase(pending)
        if pending.kind == "reschedule":
            await clinic.reschedule_appointment(pending.appointment_id, pending.start)
            return self._result_phrase(pending)
        await clinic.create_appointment(
            patient=session_id,
            doctor_id=pending.doctor_id,
            start=pending.start,
            idempotency_key=pending.idempotency_key,
        )
        return self._result_phrase(pending)

    async def _push_background(
        self,
        session_id: str,
        text: str,
        *,
        request: int | None = None,
        pending: PendingAction | None = None,
        draft: BookingDraft | None = None,
    ) -> bool:
        """Фоновое сообщение; предложение начинает ждать «да» вместе с ним."""
        speech, voiced = await self._render_speech(text)
        session = self._session(session_id)
        if pending is not None and not voiced:
            # Если пациент не услышал условия, согласие принимать нельзя.
            if pending.kind != "cancel":
                draft = BookingDraft(
                    action=pending.kind, doctor_id=pending.doctor_id,
                    day=pending.start.date(), at=pending.start.time(),
                )
            pending = None
            speech = self._canned["offer_audio_failed"]
        if request is not None:
            if request != session.request:
                return False
            session.pending = pending
            session.draft = draft
            session.searching = False
        message_id = uuid.uuid4().hex
        session.messages.append(
            {
                "kind": "background",
                "turn_id": message_id,
                "text": speech.text,
                "tts_text": speech.tts_text,
                "audio_url": self._store_audio(message_id, speech.audio),
                "at": time.time(),
            }
        )
        return True

    # --- вспомогательное

    def _session(self, session_id: str) -> Session:
        return self.sessions.setdefault(session_id, Session())

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _store_audio(self, message_id: str, audio: bytes) -> str:
        name = f"{message_id}.wav"
        self.audio[name] = audio
        return f"/audio/{name}"

    def _offer(
        self, kind: str, doctor_id: str, start: datetime, appointment_id: str | None = None
    ) -> PendingAction:
        names = {doctor["id"]: doctor["name"] for doctor in self.doctors}
        return PendingAction(
            kind=kind,
            doctor_id=doctor_id,
            doctor_name=names.get(doctor_id, doctor_id),
            start=start,
            appointment_id=appointment_id,
            include_year=self.today is not None and start.year != self.today.year,
        )

    def _doctors_list_phrase(self) -> str:
        listed = ", ".join(f"{doc['specialty']} {doc['surname']}" for doc in self.doctors)
        return f"У нас принимают: {listed}. К кому вас записать?"

    async def _last_record(self, session_id: str) -> dict | None:
        async with self._session(session_id).lock:
            records = await clinic.list_appointments(session_id)
        return records[-1] if records else None

    def get_turn(self, turn_id: str) -> dict | None:
        return self.turns.get(turn_id)

    def get_messages(self, session_id: str) -> list[dict]:
        session = self.sessions.get(session_id)
        return list(session.messages) if session else []

    def get_audio(self, name: str) -> bytes | None:
        return self.audio.get(name)
