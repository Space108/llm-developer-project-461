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


AGREE = frozenset(
    "да ага угу давай давайте хорошо конечно верно правильно подтверждаю согласен согласна "
    "подходит устраивает записывайте оформляйте переносите отменяйте".split()
)
# Слова, которые не меняют смысл согласия или отказа.
FILLER = frozenset(
    "ну вот так все это точно именно пожалуйста спасибо большое меня мне мою запись "
    "запишите перенесите отмените".split()
)
# С этих слов отказ может начинаться: «да нет», «ну не надо», «я передумал».
BEFORE_REFUSAL = frozenset("да ага ну ой я хорошо спасибо извините".split())
# Отказ после «не», если в реплике больше ничего нет: «не хочу», «не записывайте».
REFUSED = frozenset(
    "надо нужно нужна хочу буду стоит подходит устраивает согласен согласна "
    "записывайте записывать записываться оформляйте переносите переносить "
    "отменяйте отменять".split()
)


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower().replace("ё", "е"))


def confirmation(text: str) -> str | None:
    """Распознаёт ответ на предложение: yes, no, partial или None.

    yes - только согласие и ничего больше. Согласие с добавкой («да, но в другой
    день») - это partial: менять по нему расписание нельзя.
    """
    tokens = words(text)
    if _is_refusal(tokens):
        return "no"
    meaning = [token for token in tokens if token not in FILLER]
    if not meaning or meaning[0] not in AGREE:
        return None
    return "yes" if AGREE.issuperset(meaning) else "partial"


def _is_refusal(tokens: list[str]) -> bool:
    start = 0
    while start < len(tokens) and tokens[start] in BEFORE_REFUSAL:
        start += 1
    rest = tokens[start:]
    if rest[:1] == ["нет"] or rest[:2] == ["не", "надо"]:
        return True
    if rest[:1] in (["передумал"], ["передумала"]):
        return True
    return (
        len(rest) > 1
        and rest[0] == "не"
        and rest[1] in REFUSED
        and (REFUSED | FILLER).issuperset(rest[2:])
    )
