"""Разбор просьбы о записи правилами: врач, дата и время из реплики."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, time, timedelta

from voice.normalize import MONTHS_GEN

MONTHS = {name: index + 1 for index, name in enumerate(MONTHS_GEN)}
MONTHS_PATTERN = "|".join(MONTHS_GEN)

# Основы слов дней недели: «сред» найдёт и «среду», и «среда».
WEEKDAYS = (
    (0, "понедельн"),
    (1, "вторн"),
    (2, "сред"),
    (3, "четверг"),
    (4, "пятниц"),
    (5, "суббот"),
    (6, "воскресень"),
)

MOVED_FROM_RE = re.compile(
    rf"\bсо?\s+(?:\d{{1,2}}\s+(?:{MONTHS_PATTERN})|(?:{'|'.join(stem for _, stem in WEEKDAYS)})\w*)"
    r"(?:\s+\S+){0,3}?\s+на\s+"
)


@dataclass
class Slots:
    doctor_id: str | None = None
    day: date | None = None
    at: time | None = None
    specialty_by_complaint: str | None = None
    pain: bool = False
    bad_date: bool = False
    bad_time: bool = False


# Узкие специальности проверяем раньше терапевта, иначе «болит зуб мудрости»
# уйдёт к терапевту вместо хирурга.
COMPLAINT_SPECIALTIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("хирург", ("удал", "мудрост", "опух", "флюс")),
    ("ортодонт", ("брекет", "прикус")),
    ("гигиенист", ("чистк", "налет", "гигиен")),
    ("терапевт", ("болит", "болят", "боль", "больно", "ноет", "пломб", "кариес")),
)

PAIN_RE = re.compile(r"\b(болит|болят|боль\w*|больно|ноет)\b")


def _word_forms(word: str) -> set[str]:
    """Формы слова в разных падежах: Смирнова -> Смирновой, Смирнову."""
    base = word.lower().replace("ё", "е")
    forms = {base}
    if base.endswith("а"):
        stem = base[:-1]
        forms.update({f"{stem}а", f"{stem}ой", f"{stem}у", f"{stem}ою", f"{stem}е"})
    elif base.endswith("я"):
        stem = base[:-1]
        forms.update({f"{stem}я", f"{stem}и", f"{stem}ю", f"{stem}ей"})
    else:
        forms.update({f"{base}а", f"{base}у", f"{base}ом", f"{base}е"})
    return forms


def _find_doctor(tokens: list[str], doctors: list[dict]) -> str | None:
    # Сначала фамилии, потом специальности: «к хирургу Иванову» называет обоих.
    for doctor in doctors:
        name_parts = (doctor.get("name") or "").split()
        surname = doctor.get("surname") or (name_parts[-1] if name_parts else "")
        if surname and set(tokens) & _word_forms(surname):
            return doctor["id"]
    for doctor in doctors:
        specialty = doctor.get("specialty") or ""
        if specialty and set(tokens) & _word_forms(specialty):
            return doctor["id"]
    return None


def _make_day(year: int, month: int, day_number: int, today: date) -> date | None:
    try:
        candidate = date(year, month, day_number)
    except ValueError:
        return None
    # Без названного года не переносим дату молча на следующий год.
    return candidate if candidate >= today else None


def _find_day(lowered: str, tokens: list[str], today: date) -> date | None:
    dot = re.search(r"\b(\d{1,2})\.(\d{1,2})(?:\.(\d{4}))?\b", lowered)
    if dot:
        day_number, month = int(dot.group(1)), int(dot.group(2))
        year = int(dot.group(3)) if dot.group(3) else today.year
        return _make_day(year, month, day_number, today)

    named = re.search(
        rf"\b(\d{{1,2}})(?:-?(?:го|е|й|х|ое))?\s+({MONTHS_PATTERN})\b"
        r"(?:\s+(\d{4})(?:\s+года)?)?",
        lowered,
    )
    if named:
        return _make_day(
            int(named.group(3)) if named.group(3) else today.year,
            MONTHS[named.group(2).lower()], int(named.group(1)), today,
        )

    # «Послезавтра» проверяем раньше «завтра» - оно содержится в длинном слове.
    if "послезавтра" in lowered:
        return today + timedelta(days=2)
    if "завтра" in lowered:
        return today + timedelta(days=1)
    if "сегодня" in lowered:
        return today

    for token in tokens:
        for weekday, stem in WEEKDAYS:
            if token.startswith(stem):
                delta = (weekday - today.weekday()) % 7
                return today + timedelta(days=delta)
    return None


def _with_meridiem(hour: int, suffix: str | None) -> int:
    if suffix in ("дня", "вечера") and hour < 12:
        return hour + 12
    if suffix in ("утра", "ночи") and hour == 12:
        return 0
    return hour


def _clinic_hour(hour: int) -> int:
    # В разговорном «в четыре часа» единственный дневной вариант — 16:00.
    return hour + 12 if 1 <= hour <= 7 else hour


def _find_time(lowered: str) -> tuple[time | None, bool]:
    """Отличаем отсутствующее время от явно названного, но неверного."""
    match = re.search(r"\b(\d+):(\d+)\b", lowered)
    if match:
        try:
            return time(int(match.group(1)), int(match.group(2))), False
        except (ValueError, OverflowError):
            return None, True

    match = re.search(
        r"\b(\d+)(?:\s*(?:часа|часов|час))?\s+(утра|дня|вечера|ночи)\b", lowered
    )
    if match:
        try:
            hour = _with_meridiem(int(match.group(1)), match.group(2))
            return time(hour), False
        except (ValueError, OverflowError):
            return None, True

    match = re.search(r"\b(\d+)\s*(?:часа|часов|час)\b", lowered)
    if match:
        try:
            return time(_clinic_hour(int(match.group(1)))), False
        except (ValueError, OverflowError):
            return None, True

    for match in re.finditer(r"\bв\s+(\d+)\b", lowered):
        following = lowered[match.end():]
        if re.match(rf"(?:-?(?:го|е|й|х|ое))?\s+(?:{MONTHS_PATTERN}|году|года)\b", following):
            continue
        if re.match(r"\.\d", following):
            continue
        try:
            return time(_clinic_hour(int(match.group(1)))), False
        except (ValueError, OverflowError):
            return None, True
    return None, False


def _find_by_complaint(lowered: str, doctors: list[dict]) -> tuple[str | None, str | None]:
    for specialty, stems in COMPLAINT_SPECIALTIES:
        if any(stem in lowered for stem in stems):
            for doctor in doctors:
                if (doctor.get("specialty") or "").lower() == specialty:
                    return doctor["id"], specialty
    return None, None


def _has_date_attempt(lowered: str) -> bool:
    if re.search(rf"\b({MONTHS_PATTERN})\b", lowered):
        return True
    if re.search(r"\b\d{1,2}\.\d{1,2}(?:\.\d{4})?\b", lowered):
        return True
    return "числ" in lowered


def parse(
    text: str, doctors: list[dict], today: date, *, use_complaints: bool = False
) -> Slots:
    """Разбирает реплику на врача, дату и время; отсутствующие части пустые."""
    lowered = text.lower().replace("ё", "е")
    tokens = re.findall(r"[^\W_]+", lowered, flags=re.UNICODE)
    doctor_id = _find_doctor(tokens, doctors)
    specialty_by_complaint: str | None = None
    if doctor_id is None and use_complaints:
        doctor_id, specialty_by_complaint = _find_by_complaint(lowered, doctors)
    # «С понедельника на среду»: нужна новая дата, старую убираем до разбора.
    target = MOVED_FROM_RE.sub("на ", lowered)
    day = _find_day(target, re.findall(r"[^\W_]+", target, flags=re.UNICODE), today)
    at, bad_time = _find_time(target)
    return Slots(
        doctor_id=doctor_id,
        day=day,
        at=at,
        specialty_by_complaint=specialty_by_complaint,
        pain=bool(PAIN_RE.search(lowered)),
        bad_date=day is None and _has_date_attempt(target),
        bad_time=bad_time,
    )
