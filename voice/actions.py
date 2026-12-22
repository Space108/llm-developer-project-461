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
