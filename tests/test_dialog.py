"""Диалоги ассистента без моделей и мока: распознавание, синтез и клиника подменены."""

import asyncio
import time
from datetime import date, datetime

import pytest

from voice import assistant as module
from voice.catalog import Item, Match

DOCTORS = [
    {"id": "smirnova", "name": "Анна Сергеевна Смирнова", "surname": "Смирнова",
     "specialty": "терапевт"},
    {"id": "ivanov", "name": "Пётр Олегович Иванов", "surname": "Иванов",
     "specialty": "хирург"},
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


@pytest.mark.parametrize("text", ["Давайте.", "Ага.", "Хорошо.", "Да, запишите меня."])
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


def test_question_after_yes_keeps_offer(clinic):
    async def scenario(talk):
        await talk.say(OFFER)
        log = await talk.say("Да, а какой у вас режим работы?")
        assert log["source"] == "template"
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
        turn = asyncio.create_task(talk.say("Какой у вас режим работы?"))
        worst = 0.0
        while not turn.done():
            started = time.perf_counter()
            await asyncio.sleep(0.01)
            worst = max(worst, time.perf_counter() - started)
        assert worst < 0.2

    run(scenario)
