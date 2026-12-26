"""Диалоги ассистента без моделей и мока: распознавание, синтез и клиника подменены."""

import asyncio
import time
from datetime import date, datetime

import httpx
import pytest

from voice import assistant as module
from voice.catalog import Item, Match

DOCTORS = [
    {"id": "smirnova", "name": "Анна Сергеевна Смирнова", "surname": "Смирнова",
     "specialty": "терапевт"},
    {"id": "ivanov", "name": "Пётр Олегович Иванов", "surname": "Иванов",
     "specialty": "хирург"},
    {"id": "kuznetsov", "name": "Дмитрий Андреевич Кузнецов", "surname": "Кузнецов",
     "specialty": "ортодонт"},
]
HOURS = Item(id="hours", answer="Работаем с 9:00 до 20:00.", examples=("Режим работы?",))
PRICE_OTHER = Item(id="price_other", answer=None, examples=("Сколько стоит пломба?",))


class FakeCatalog:
    items = [HOURS, PRICE_OTHER]
    delay = 0.0

    def match(self, text: str) -> Match:
        time.sleep(self.delay)
        return Match(item=HOURS if "режим" in text.lower() else None, score=0.5)


class FakeRecognizer:
    def transcribe(self, wav: bytes) -> str:
        return wav.decode("utf-8")


class FakeClinic:
    """Расписание в памяти: по воскресеньям приёма нет, остальные дни свободны."""

    def __init__(self) -> None:
        self.records: list[dict] = []

    async def get_clinic(self) -> dict:
        return {"name": "Улыбка", "today": "2026-12-01", "hours": "с 9 до 20"}

    async def get_doctors(self) -> list[dict]:
        return DOCTORS

    async def get_free_slots(self, doctor_id: str, day: date) -> list[datetime]:
        await asyncio.sleep(0.02)
        if day.weekday() == 6:
            return []
        return [datetime(day.year, day.month, day.day, hour) for hour in range(9, 20)]

    async def create_appointment(self, patient, doctor_id, start, idempotency_key) -> dict:
        await asyncio.sleep(0.02)
        record = {"id": idempotency_key, "patient": patient, "doctor_id": doctor_id,
                  "start": start.isoformat(timespec="minutes")}
        self.records.append(record)
        return record

    async def reschedule_appointment(self, appointment_id: str, start: datetime) -> dict:
        record = next(r for r in self.records if r["id"] == appointment_id)
        record["start"] = start.isoformat(timespec="minutes")
        return record

    async def cancel_appointment(self, appointment_id: str) -> dict:
        record = next(r for r in self.records if r["id"] == appointment_id)
        self.records.remove(record)
        return record

    async def list_appointments(self, patient: str) -> list[dict]:
        return [r for r in self.records if r["patient"] == patient]


class Talk:
    def __init__(self, bot: module.Assistant) -> None:
        self.bot = bot

    async def say(self, text: str, *, wait: bool = True) -> dict:
        _, log = await self.bot.turn("p1", text.encode("utf-8"))
        if wait:
            await self.settle()
        return log

    async def settle(self) -> None:
        while self.bot._background_tasks:
            await asyncio.gather(*self.bot._background_tasks)

    def background(self) -> list[str]:
        return [m["text"] for m in self.bot.get_messages("p1") if m["kind"] == "background"]


@pytest.fixture
def clinic(monkeypatch):
    fake = FakeClinic()
    monkeypatch.setattr(module, "clinic", fake)
    monkeypatch.setattr(module, "make_recognizer", FakeRecognizer)
    monkeypatch.setattr(module, "Catalog", FakeCatalog)
    monkeypatch.setattr(module, "synthesize", lambda text: b"wav")
    monkeypatch.setattr(module.llm, "answer", lambda question, facts: ("Ответ LLM.", 3))
    return fake


def run(scenario) -> None:
    async def wrapper() -> None:
        bot = module.Assistant()
        await bot.start()
        await scenario(Talk(bot))

    asyncio.run(wrapper())


def booked(clinic: FakeClinic) -> list[tuple[str, str]]:
    return [(r["doctor_id"], r["start"]) for r in clinic.records]


def test_yes_does_not_confirm_offer_replaced_by_new_request(clinic):
    async def scenario(talk):
        await talk.say("Запишите меня к Смирновой на 5 декабря в 14:00.")
        await talk.say("Запишите меня к Иванову на 7 декабря в 11:00.", wait=False)
        assert (await talk.say("Да, записывайте."))["source"] == "clarify"
        assert booked(clinic) == []
        await talk.say("Да, записывайте.")
        assert booked(clinic) == [("ivanov", "2026-12-07T11:00")]

    run(scenario)


def test_outdated_search_does_not_offer(clinic):
    async def scenario(talk):
        await talk.say("Запишите меня к Смирновой на 5 декабря.", wait=False)
        await talk.say("Запишите меня к Иванову на 7 декабря.")
        assert len(talk.background()) == 1
        assert "Иванов" in talk.background()[0]

    run(scenario)


def test_no_right_after_yes_is_honest(clinic):
    async def scenario(talk):
        await talk.say("Запишите меня к Смирновой на 8 декабря в 11:00.")
        await talk.say("Да, записывайте.", wait=False)
        log = await talk.say("Нет.")
        assert log["source"] == "clarify"
        assert "Уже выполняю" in log["text"]
        assert len(booked(clinic)) == 1

    run(scenario)


def test_double_yes_books_once(clinic):
    async def scenario(talk):
        await talk.say("Запишите меня к Смирновой на 8 декабря в 11:00.")
        await talk.say("Да.", wait=False)
        assert (await talk.say("Да."))["source"] == "action"
        assert len(booked(clinic)) == 1

    run(scenario)


def test_cancel_during_booking_sees_new_record(clinic):
    async def scenario(talk):
        await talk.say("Запишите меня к Смирновой на 8 декабря в 11:00.")
        await talk.say("Да, записывайте.", wait=False)
        await talk.say("Отмените мою запись.")
        assert "Отменить запись?" in talk.background()[-1]
        await talk.say("Да, отменяйте.")
        assert booked(clinic) == []

    run(scenario)


def test_day_off_keeps_doctor_and_time(clinic):
    async def scenario(talk):
        await talk.say("Запишите меня к Смирновой на 6 декабря в 15:00.")
        assert "другой день" in talk.background()[-1]
        assert (await talk.say("На 9 декабря."))["source"] == "action"
        assert "Смирнова, 9 декабря в 15:00" in talk.background()[-1]

    run(scenario)


def test_question_inside_draft_gets_template(clinic):
    async def scenario(talk):
        await talk.say("Запишите меня к Смирновой.")
        assert (await talk.say("Какой у вас режим работы?"))["source"] == "template"
        assert (await talk.say("На 9 декабря."))["source"] == "action"

    run(scenario)


def test_reschedule_keeps_time_named_before_day(clinic):
    async def scenario(talk):
        await talk.say("Запишите меня к Смирновой на 9 декабря в 11:00.")
        await talk.say("Да, записывайте.")
        log = await talk.say("Перенесите мою запись на 15:00.")
        assert "перенести" in log["text"]
        await talk.say("На 10 декабря.")
        await talk.say("Да, записывайте.")
        assert booked(clinic) == [("smirnova", "2026-12-10T15:00")]

    run(scenario)


def test_new_booking_replaces_reschedule_draft(clinic):
    async def scenario(talk):
        await talk.say("Перенесите мою запись.")
        await talk.say("Нет, лучше запишите меня к Иванову.")
        await talk.say("На 10 декабря в 12:00.")
        assert "Иванов, 10 декабря в 12:00. Записать вас?" in talk.background()[-1]

    run(scenario)


def test_no_keeps_appointment_and_says_so(clinic):
    async def scenario(talk):
        await talk.say("Запишите меня к Смирновой на 9 декабря в 11:00.")
        await talk.say("Да, записывайте.")
        await talk.say("Отмените мою запись.")
        assert (await talk.say("Нет, не отменяйте."))["text"] == "Хорошо, запись остаётся."
        assert len(booked(clinic)) == 1

    run(scenario)


OFFER = "Запишите меня к Смирновой на 8 декабря в 11:00."


@pytest.mark.parametrize("text", [
    "Да нет, не надо.", "Да подождите.", "Да, но лучше в другой день.",
    "Да, только не к Смирновой.", "Да, отменяйте.", "Да, запишите к Иванову.",
    "Да, а какой у вас режим работы?", "Хорошо, я подумаю.",
])
def test_yes_with_addition_does_not_book(clinic, text):
    async def scenario(talk):
        await talk.say(OFFER)
        await talk.say(text)
        assert booked(clinic) == []

    run(scenario)


@pytest.mark.parametrize("text", ["Да.", "Подтверждаю.", "Да, запишите меня."])
def test_colloquial_yes_books(clinic, text):
    async def scenario(talk):
        await talk.say(OFFER)
        await talk.say(text)
        assert booked(clinic) == [("smirnova", "2026-12-08T11:00")]

    run(scenario)


@pytest.mark.parametrize("text", ["Да подождите.", "Да, записывайте.", "Да нет, не надо."])
def test_unclear_yes_does_not_cancel(clinic, text):
    async def scenario(talk):
        await talk.say(OFFER)
        await talk.say("Да.")
        await talk.say("Отмените мою запись.")
        await talk.say(text)
        assert len(booked(clinic)) == 1

    run(scenario)


def test_yes_but_other_day_keeps_doctor_and_time(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        assert "На какой день" in (await talk.say("Да, но лучше в другой день."))["text"]
        await talk.say("На 9 декабря.")
        assert "Смирнова, 9 декабря в 11:00. Записать вас?" in talk.background()[-1]
        await talk.say("Да.")
        assert booked(clinic) == [("smirnova", "2026-12-09T11:00")]

    run(scenario)


def test_yes_but_other_time_keeps_doctor_and_day(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        assert (await talk.say("Да, но в другое время."))["source"] == "clarify"
        await talk.say("В 15:00.")
        assert "Смирнова, 8 декабря в 15:00. Записать вас?" in talk.background()[-1]

    run(scenario)


def test_yes_with_other_doctor_makes_new_offer(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        await talk.say("Да, запишите к Иванову.")
        assert "Иванов, 8 декабря в 11:00. Записать вас?" in talk.background()[-1]

    run(scenario)


def test_question_after_yes_invalidates_offer(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        log = await talk.say("Да, а какой у вас режим работы?")
        assert log["source"] == "template"
        await talk.say("Да.")
        assert booked(clinic) == []
        await talk.say("Да, запишите меня.")
        assert "Записать вас?" in talk.background()[-1]
        assert booked(clinic) == []
        await talk.say("Да.")
        assert len(booked(clinic)) == 1

    run(scenario)


def test_thanks_after_booking_is_not_confirmation(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        await talk.say("Да.")
        assert (await talk.say("Хорошо, спасибо."))["source"] == "generated"

    run(scenario)


def test_catalog_search_does_not_block_other_turns(clinic, monkeypatch):
    monkeypatch.setattr(FakeCatalog, "delay", 0.3)

    async def scenario(talk):
        turn = asyncio.create_task(talk.say("Когда вы открываетесь?"))
        worst = 0.0
        while not turn.done():
            started = time.perf_counter()
            await asyncio.sleep(0.01)
            worst = max(worst, time.perf_counter() - started)
        assert worst < 0.2

    run(scenario)


@pytest.mark.parametrize("action", ["book", "cancel", "reschedule"])
def test_question_and_polite_reply_do_not_change_schedule(clinic, action):
    async def scenario(talk):
        await talk.say(OFFER)
        if action != "book":
            await talk.say("Да.")
            await talk.say(
                "Отменить запись?" if action == "cancel" else
                "Перенесите запись на 9 декабря."
            )
        before = booked(clinic)
        await talk.say("Какой у вас адрес?")
        await talk.say("Хорошо, спасибо.")
        await talk.say("Да.")
        assert booked(clinic) == before
        assert talk.bot._session("p1").pending is None

    run(scenario)


@pytest.mark.parametrize("text", ["Хорошо.", "Ага.", "Хорошо, спасибо.", "Давайте."])
def test_polite_acknowledgement_does_not_book(clinic, text):
    async def scenario(talk):
        await talk.say(OFFER)
        assert (await talk.say(text))["source"] == "clarify"
        assert booked(clinic) == []
        await talk.say("Да.")
        assert len(booked(clinic)) == 1

    run(scenario)


def test_question_is_not_complaint_inside_draft(clinic):
    async def scenario(talk):
        await talk.say("Запишите меня к Кузнецову.")
        log = await talk.say("А лечить зубы не больно?")
        assert log["source"] == "generated"
        assert talk.bot._session("p1").draft.doctor_id == "kuznetsov"
        await talk.say("На 7-го декабря в 4 часа.")
        assert "Кузнецов, 7 декабря в 16:00" in talk.background()[-1]

    run(scenario)


def test_short_hours_question_while_offer_open(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        assert (await talk.say("Режим работы?"))["source"] == "template"
        assert talk.bot._session("p1").pending is None
        assert booked(clinic) == []

    run(scenario)


def test_yes_book_without_offer_starts_draft(clinic):
    async def scenario(talk):
        log = await talk.say("Да, запишите меня.")
        assert "Что вас беспокоит" in log["text"]
        assert booked(clinic) == []

    run(scenario)


@pytest.mark.parametrize("text", ["На 30 ноября.", "На 30 февраля."])
def test_invalid_date_never_creates_offer_even_with_old_date(clinic, text):
    async def scenario(talk):
        await talk.say(OFFER)
        assert (await talk.say("Да, но " + text))["source"] == "clarify"
        assert talk.bot._session("p1").pending is None
        await talk.say("Да.")
        assert not booked(clinic)

    run(scenario)


@pytest.mark.parametrize("action", ["book", "reschedule"])
def test_slot_conflict_offers_another_slot_requiring_new_consent(clinic, monkeypatch, action):
    old_create = clinic.create_appointment
    old_move = clinic.reschedule_appointment

    def conflict():
        req = httpx.Request("POST", "http://clinic/appointments")
        return httpx.HTTPStatusError("busy", request=req, response=httpx.Response(409, request=req))

    async def scenario(talk):
        await talk.say(OFFER)
        if action == "reschedule":
            await talk.say("Да.")
            await talk.say("Перенесите запись на 9 декабря.")
        pending = talk.bot._session("p1").pending
        before = booked(clinic)

        async def fail(*args, **kwargs):
            raise conflict()

        if action == "book":
            monkeypatch.setattr(clinic, "create_appointment", fail)
        else:
            monkeypatch.setattr(clinic, "reschedule_appointment", fail)
        await talk.say("Да.")
        replacement = talk.bot._session("p1").pending
        assert replacement and replacement.start != pending.start
        assert replacement.idempotency_key != pending.idempotency_key
        assert not replacement.confirmed
        assert booked(clinic) == before
        assert "уже занято" in talk.background()[-1]
        monkeypatch.setattr(clinic, "create_appointment", old_create)
        monkeypatch.setattr(clinic, "reschedule_appointment", old_move)
        await talk.say("Да.")
        assert booked(clinic) == [
            (replacement.doctor_id, replacement.start.isoformat(timespec="minutes"))
        ]

    run(scenario)


def test_unknown_payment_does_not_call_model(clinic, monkeypatch):
    def fail(*args):
        pytest.fail("Запустилась LLM для неизвестного способа оплаты")

    monkeypatch.setattr(module.llm, "answer", fail)

    async def scenario(talk):
        log = await talk.say("Можно оплатить картой?")
        assert "администратор" in log["text"]
        assert log["llm_calls"] == 0
        assert "Кузнецов" in talk.bot.facts
        assert HOURS.answer in talk.bot.facts

    run(scenario)


def test_embedding_failure_falls_back_to_llm(clinic, monkeypatch):
    def fail(*args):
        raise RuntimeError("embedding unavailable")

    monkeypatch.setattr(FakeCatalog, "match", fail)

    async def scenario(talk):
        assert (await talk.say("Какие у вас врачи?"))["source"] == "generated"

    run(scenario)


def test_model_failures_become_spoken_reply(clinic, monkeypatch):
    def fail(*args):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(FakeCatalog, "match", fail)
    monkeypatch.setattr(module.llm, "answer", fail)

    async def scenario(talk):
        log = await talk.say("Какие у вас врачи?")
        assert log["source"] == "clarify"
        assert "Попробуйте" in log["text"]
        assert log["llm_calls"] == 1
        assert talk.bot.get_messages("p1")[-1]["audio_url"]

    run(scenario)


def test_yes_received_before_offer_was_displayed_does_not_confirm(clinic, monkeypatch):
    old_transcribe = FakeRecognizer.transcribe

    def slow_yes(self, wav):
        if wav == "Да.".encode():
            time.sleep(0.08)
        return old_transcribe(self, wav)

    monkeypatch.setattr(FakeRecognizer, "transcribe", slow_yes)

    async def scenario(talk):
        await talk.say(OFFER, wait=False)
        log = await talk.say("Да.")
        assert log["source"] == "clarify"
        assert booked(clinic) == []
        assert talk.bot._session("p1").pending is not None
        await talk.say("Да.")
        assert len(booked(clinic)) == 1

    run(scenario)


@pytest.mark.parametrize("action", ["book", "cancel", "reschedule"])
@pytest.mark.parametrize("question", [
    "Расскажите про оплату", "Цена консультации", "У вас есть парковка",
    "Парковка поблизости", "Вы принимаете карты",
])
def test_intervening_information_disarms_consent(clinic, action, question):
    async def scenario(talk):
        await talk.say(OFFER)
        if action != "book":
            await talk.say("Да.")
            await talk.say(
                "Отменить запись?" if action == "cancel" else
                "Перенесите запись на 9 декабря."
            )
        before = booked(clinic)
        await talk.say(question)
        assert talk.bot._session("p1").pending is None
        await talk.say("Да.")
        assert booked(clinic) == before

    run(scenario)


@pytest.mark.parametrize("question", [
    "А лечить зубы не больно", "А лечить зубы больно", "Больно лечить зубы",
])
def test_unpunctuated_treatment_question_keeps_selected_doctor(clinic, question):
    async def scenario(talk):
        await talk.say("Запишите меня к Кузнецову")
        assert (await talk.say(question))["source"] == "generated"
        assert talk.bot._session("p1").draft.doctor_id == "kuznetsov"
        await talk.say("На 7-го декабря в 4 часа")
        assert "Кузнецов, 7 декабря в 16:00" in talk.background()[-1]
        assert booked(clinic) == []

    run(scenario)


def test_polite_booking_request_starts_draft(clinic):
    async def scenario(talk):
        log = await talk.say("Можно ли записаться к Кузнецову?")
        assert "На какой день" in log["text"]
        await talk.say("На 7 декабря в 4 часа")
        assert "Кузнецов, 7 декабря в 16:00" in talk.background()[-1]
        assert not booked(clinic)
        await talk.say("Да.")
        assert booked(clinic) == [("kuznetsov", "2026-12-07T16:00")]

    run(scenario)


@pytest.mark.parametrize("time_text", ["25 часов", "24", "99 утра", "4:99"])
def test_invalid_spoken_hour_requires_correction(clinic, time_text):
    async def scenario(talk):
        log = await talk.say(f"Запишите меня к Кузнецову на 7 декабря в {time_text}")
        assert "Не удалось разобрать время" in log["text"]
        assert talk.bot._session("p1").pending is None
        await talk.say("Да")
        assert not booked(clinic)
        await talk.say("В 4 часа")
        assert "Кузнецов, 7 декабря в 16:00" in talk.background()[-1]

    run(scenario)


def test_invalid_hour_retires_previous_offer(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        assert "Не удалось разобрать время" in (await talk.say("Да, но в 25 часов"))["text"]
        assert talk.bot._session("p1").pending is None
        await talk.say("Да")
        assert not booked(clinic)
        await talk.say("В 4 часа")
        assert "Смирнова, 8 декабря в 16:00" in talk.background()[-1]

    run(scenario)


def test_unrecognized_short_turn_retires_previous_offer(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        assert (await talk.say("The."))["source"] == "clarify"
        await talk.say("Да")
        assert not booked(clinic)

    run(scenario)


def test_invalid_hour_in_open_offer_needs_valid_correction(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        assert "Не удалось разобрать время" in (await talk.say("В 25 часов"))["text"]
        assert talk.bot._session("p1").pending is None
        assert "Не удалось разобрать время" in (await talk.say("На 9 декабря"))["text"]
        await talk.say("Да")
        assert not booked(clinic)
        await talk.say("В 4 часа")
        assert "Смирнова, 9 декабря в 16:00" in talk.background()[-1]
        await talk.say("Да")
        assert booked(clinic) == [("smirnova", "2026-12-09T16:00")]

    run(scenario)


def test_conflicting_commands_cannot_cancel_appointment(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        await talk.say("Да.")
        await talk.say("Отменить запись?")
        await talk.say("Да, запишите, отмените")
        assert talk.bot._session("p1").pending is None
        await talk.say("Да")
        assert len(booked(clinic)) == 1

    run(scenario)


def test_valid_time_correction_requires_fresh_offer(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        original = talk.bot._session("p1").pending
        await talk.say("В 4 часа")
        replacement = talk.bot._session("p1").pending
        assert replacement and original is not replacement
        assert "Смирнова, 8 декабря в 16:00" in talk.background()[-1]
        assert not booked(clinic)
        await talk.say("Да")
        assert booked(clinic) == [("smirnova", "2026-12-08T16:00")]

    run(scenario)


def test_unrelated_followup_does_not_restart_interrupted_booking(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        await talk.say("Расскажите про оплату")
        await talk.say("У вас есть парковка")
        assert talk.bot._session("p1").pending is None
        await talk.say("Да")
        assert not booked(clinic)
        await talk.say("Да, запишите меня")
        assert talk.bot._session("p1").pending is not None
        assert not booked(clinic)
        await talk.say("Да")
        assert len(booked(clinic)) == 1

    run(scenario)


def test_question_during_search_keeps_fields_but_disarms_offer(clinic):
    async def scenario(talk):
        await talk.say(OFFER, wait=False)
        await talk.say("Расскажите про оплату")
        assert talk.bot._session("p1").pending is None
        assert not talk.background()
        await talk.say("Да")
        assert not booked(clinic)
        await talk.say("Да, запишите меня")
        assert "Смирнова, 8 декабря в 11:00" in talk.background()[-1]
        assert not booked(clinic)

    run(scenario)


def test_short_price_question_gets_known_template(clinic, monkeypatch):
    consultation = Item(
        id="price_consultation",
        answer="Первичная консультация стоматолога стоит 1 200 ₽.",
        examples=("Сколько стоит консультация?",),
    )
    monkeypatch.setattr(FakeCatalog, "items", [*FakeCatalog.items, consultation])

    async def scenario(talk):
        await talk.say(OFFER)
        log = await talk.say("Цена консультации")
        assert log["text"] == consultation.answer
        assert log["source"] == "template"
        assert log["llm_calls"] == log["tts_calls"] == 0
        await talk.say("Да")
        assert not booked(clinic)

    run(scenario)


@pytest.mark.parametrize("phrase", [
    "А вы в субботу работаете",
    "А Кузнецов в субботу принимает",
    "Кузнецов в субботу свободен",
    "В субботу у вас много клиентов",
    "Да, но в субботу у вас много клиентов",
])
@pytest.mark.parametrize("has_offer", [True, False])
def test_schedule_words_in_other_topic_never_search(clinic, phrase, has_offer):
    async def scenario(talk):
        await talk.say(OFFER if has_offer else "Запишите меня к Кузнецову")
        before_background = list(talk.background())
        await talk.say(phrase)
        assert talk.bot._session("p1").pending is None
        assert talk.background() == before_background
        await talk.say("Да")
        assert not booked(clinic)

    run(scenario)


@pytest.mark.parametrize("phrase", [
    "Отменить запись не надо",
    "Я не хочу отменять запись к Смирновой",
    "Переносить запись не нужно",
])
def test_negated_request_never_creates_proposal(clinic, phrase):
    async def scenario(talk):
        await talk.say(OFFER)
        await talk.say("Да")
        before = booked(clinic)
        await talk.say(phrase)
        assert talk.bot._session("p1").pending is None
        await talk.say("Да")
        assert before == booked(clinic)

    run(scenario)


def test_refusal_while_cancel_search_pending_disarms_background(clinic, monkeypatch):
    old_list = clinic.list_appointments

    async def slow_list(patient):
        await asyncio.sleep(.05)
        return await old_list(patient)

    monkeypatch.setattr(clinic, "list_appointments", slow_list)

    async def scenario(talk):
        await talk.say(OFFER)
        await talk.say("Да")
        await talk.say("Отменить запись?", wait=False)
        await talk.say("Нет")
        assert talk.bot._session("p1").pending is None
        assert not talk.bot._session("p1").searching
        await talk.say("Да")
        assert len(booked(clinic)) == 1

    run(scenario)


def test_yes_book_verb_without_offer_starts_draft(clinic):
    async def scenario(talk):
        log = await talk.say("Да, записывайте")
        assert "Что вас беспокоит" in log["text"]
        assert not booked(clinic)

    run(scenario)


def test_reschedule_asks_confirmation_for_destination_date(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        await talk.say("Да")
        await talk.say("Перенесите с 8-го декабря на 10-е декабря")
        assert "10 декабря" in talk.background()[-1]
        assert booked(clinic) == [("smirnova", "2026-12-08T11:00")]
        await talk.say("Да")
        assert booked(clinic)[0][1].startswith("2026-12-10")

    run(scenario)


def test_two_patients_compete_for_slot_through_http_endpoints(monkeypatch):
    from stand import server
    from voice import clinic as real_clinic
    from voice.app import app

    monkeypatch.setenv("CLINIC_TODAY", "2026-12-01")
    monkeypatch.setattr(server, "DELAY", 0.02)
    monkeypatch.setattr(server, "appointments", {})
    monkeypatch.setattr(server, "by_key", {})
    monkeypatch.setattr(module, "make_recognizer", FakeRecognizer)
    monkeypatch.setattr(module, "Catalog", FakeCatalog)
    monkeypatch.setattr(module, "synthesize", lambda text: b"wav")
    monkeypatch.setattr(module.llm, "answer", lambda question, facts: ("Ответ LLM.", 3))

    def stand_client():
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://clinic",
        )

    monkeypatch.setattr(real_clinic, "_client", stand_client)

    async def scenario():
        bot = module.Assistant()
        await bot.start()
        monkeypatch.setattr(app.state, "assistant", bot, raising=False)

        async def settle():
            while bot._background_tasks:
                await asyncio.gather(*bot._background_tasks)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://voice",
        ) as api:
            async def say(patient, text):
                result = await api.post(
                    "/turns", data={"session_id": patient},
                    files={"audio": ("voice.wav", text.encode(), "audio/wav")},
                )
                assert result.status_code == 200
                return result.json()

            start = (await real_clinic.get_free_slots("smirnova", date(2026, 12, 8)))[0]
            text = f"Запишите меня к Смирновой на 8 декабря в {start:%H:%M}"
            await asyncio.gather(say("p1", text), say("p2", text))
            await settle()
            assert bot.sessions["p1"].pending.start == bot.sessions["p2"].pending.start == start
            await asyncio.gather(say("p1", "Да"), say("p2", "Да"), say("p2", "Да"))
            await settle()
            records = await real_clinic.list_appointments("p1")
            records += await real_clinic.list_appointments("p2")
            assert len(records) == 1
            winner = records[0]["patient"]
            loser = "p2" if winner == "p1" else "p1"
            alternative = bot.sessions[loser].pending
            assert alternative is not None
            assert alternative.start != start and not alternative.confirmed
            await say(loser, "Да")
            await settle()
            assert len(await real_clinic.list_appointments(loser)) == 1
            await say(loser, "Отменить запись?")
            await settle()
            await say(loser, "Да")
            await settle()
            assert not await real_clinic.list_appointments(loser)
            assert len(await real_clinic.list_appointments(winner)) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("lost_responses", [1, 2])
def test_lost_post_response_retries_same_key_and_reconciles(monkeypatch, lost_responses):
    from stand import server
    from voice import clinic as real_clinic

    monkeypatch.setenv("CLINIC_TODAY", "2026-12-01")
    monkeypatch.setattr(server, "DELAY", 0)
    monkeypatch.setattr(server, "appointments", {})
    monkeypatch.setattr(server, "by_key", {})
    monkeypatch.setattr(module, "make_recognizer", FakeRecognizer)
    monkeypatch.setattr(module, "Catalog", FakeCatalog)
    monkeypatch.setattr(module, "synthesize", lambda text: b"wav")
    monkeypatch.setattr(module.llm, "answer", lambda question, facts: ("Ответ LLM.", 3))

    def stand_client():
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://clinic",
        )

    monkeypatch.setattr(real_clinic, "_client", stand_client)
    original_create = real_clinic.create_appointment
    keys = []

    async def lose_response(patient, doctor_id, start, idempotency_key):
        keys.append(idempotency_key)
        result = await original_create(patient, doctor_id, start, idempotency_key)
        if len(keys) <= lost_responses:
            raise httpx.ReadTimeout("Ответ потерян после записи")
        return result

    monkeypatch.setattr(real_clinic, "create_appointment", lose_response)

    async def scenario(talk):
        await talk.say(OFFER)
        await talk.say("Да")
        assert len(keys) == 2 and keys[0] == keys[1]
        assert len(await real_clinic.list_appointments("p1")) == 1
        assert talk.bot.sessions["p1"].uncertain is None
        assert "Готово! Вы записаны" in talk.background()[-1]
        await talk.say("Да")
        assert len(await real_clinic.list_appointments("p1")) == 1

    run(scenario)


def test_unresolved_write_blocks_new_mutation_until_verified(clinic, monkeypatch):
    attempted = []

    async def fail_create(patient, doctor_id, start, idempotency_key):
        attempted.append(idempotency_key)
        raise httpx.ReadTimeout("Результат неизвестен")

    monkeypatch.setattr(clinic, "create_appointment", fail_create)

    async def scenario(talk):
        await talk.say(OFFER)
        await talk.say("Да")
        session = talk.bot.sessions["p1"]
        assert session.uncertain is not None
        assert len(attempted) == 2 and attempted[0] == attempted[1]
        assert "Не удалось подтвердить" in talk.background()[-1]
        await talk.say(OFFER)
        await talk.say("Да")
        assert len(attempted) == 2
        assert session.pending is None
        # Клиника позже подтверждает выполнение, без нового POST.
        p = session.uncertain
        clinic.records.append({
            "id": "restored", "patient": "p1", "doctor_id": p.doctor_id,
            "start": p.start.isoformat(timespec="minutes"),
        })
        result = await talk.say(OFFER)
        assert "Готово! Вы записаны" in result["text"]
        assert session.uncertain is None
        assert len(clinic.records) == 1
        assert len(attempted) == 2

    run(scenario)


def test_tts_failure_after_write_preserves_result_message(clinic, monkeypatch):
    async def scenario(talk):
        await talk.say(OFFER)

        def fail_result(text):
            if "Готово" in text:
                raise RuntimeError("Piper unavailable")
            return b"wav"

        monkeypatch.setattr(module, "synthesize", fail_result)
        await talk.say("Да")
        assert len(booked(clinic)) == 1
        message = talk.bot.get_messages("p1")[-1]
        assert "Готово! Вы записаны" in message["text"]
        assert "Озвучить ответ не удалось" in message["tts_text"]
        assert message["audio_url"]

    run(scenario)


def test_failed_offer_audio_cannot_be_confirmed(clinic, monkeypatch):
    async def scenario(talk):
        monkeypatch.setattr(module, "synthesize", lambda text: (_ for _ in ()).throw(
            RuntimeError("Piper unavailable")
        ))
        await talk.say(OFFER)
        assert "Озвучить предложение не удалось" in talk.background()[-1]
        assert talk.bot.sessions["p1"].pending is None
        await talk.say("Да")
        assert not booked(clinic)

    run(scenario)


def test_generated_answer_falls_back_to_cached_audio(clinic, monkeypatch):
    async def scenario(talk):
        def fail(text):
            raise RuntimeError("Piper unavailable")

        monkeypatch.setattr(module, "synthesize", fail)
        log = await talk.say("Что делать с брекетами?")
        assert log["text"] == "Ответ LLM."
        assert "Озвучить ответ не удалось" in log["tts_text"]
        assert talk.bot.get_messages("p1")[-1]["audio_url"]

    run(scenario)
