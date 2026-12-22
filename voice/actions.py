"""Распознавание действия по реплике пациента: запись, перенос, отмена."""

from __future__ import annotations

import re


def detect(text: str) -> str | None:
    """Возвращает book, reschedule, cancel или None.

    Запись проверяем последней: слово «запись» есть и в отмене («отменить
    запись»), и в переносе («перенесите мою запись»).
    """
    lowered = text.lower().replace("ё", "е")
    if re.search(r"отмен", lowered):
        return "cancel"
    if re.search(r"перенес|перенос", lowered):
        return "reschedule"
    if re.search(r"запиш|записа|запись|бронир", lowered):
        return "book"
    return None


def confirmation(text: str) -> str | None:
    """Распознаёт подтверждение или отказ: yes, no или None."""
    tokens = re.findall(r"[^\W_]+", text.lower().replace("ё", "е"), flags=re.UNICODE)
    if not tokens:
        return None
    if tokens[0] in ("да", "подтверждаю", "записывайте", "согласен", "согласна"):
        return "yes"
    if tokens[0] == "нет" or tokens[:2] == ["не", "надо"]:
        return "no"
    return None
