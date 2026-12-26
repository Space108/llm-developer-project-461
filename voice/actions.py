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
# Само по себе «хорошо» (как и «угу») не разрешает менять расписание.
EXPLICIT_AGREE = frozenset(
    "да подтверждаю согласен согласна записывайте оформляйте переносите отменяйте "
    "запишите перенесите отмените".split()
)

# Вопросы о клинике и лечении не должны превращаться в просьбу о записи,
# даже если в них есть название врача, дата или слово «больно».
PAYMENT_RE = re.compile(
    r"\b(?:оплат\w*|картой|картою|наличными|безнал\w*|принимаете\s+карт\w*)\b"
)
INFO_RE = re.compile(
    r"\b(?:цен[аыуе]|стоимост\w*|адрес|"
    r"режим работы|часы работы|не больно|больно ли|сколько|поч[её]м|почему|зачем)\b"
    r"|\b(?:лечить|сверлить|удалять|ставить|лечени\w*|удалени\w*|укол\w*)\b"
    r"[^.!?]*\bбольно\b"
    r"|\bбольно\b[^.!?]*"
    r"\b(?:лечить|сверлить|удалять|ставить|лечени\w*|удалени\w*|укол\w*)\b"
)
QUESTION_RE = re.compile(
    r"\b(?:как(?:ой|ая|ое|ие|ова)?|где|когда|можно ли|ли|"
    r"расскажите|объясните|подскажите)\b"
)
LEADING_REQUEST_RE = re.compile(
    r"^(?:пожалуйста[, ]+)?(?:хочу\b|нужно\b|надо\b|запишите\b|"
    r"перенесите\b|отмените\b|записаться\b|отменить\b|перенести\b)"
)
POLITE_REQUEST_RE = re.compile(
    r"^(?:(?:подскажите|скажите|пожалуйста)[, ]+)?"
    r"(?:можно|могу|можете)(?:\s+ли)?(?:\s+(?:мне|меня|я|вы|мою запись))?"
    r"\s+(?:записаться|записать|перенести|отменить)\b"
)


def is_question(text: str) -> bool:
    lowered = text.lower().replace("ё", "е").strip()
    if PAYMENT_RE.search(lowered) or INFO_RE.search(lowered):
        return True
    # «Можно ли записаться?» — вежливая просьба, а не вопрос о клинике.
    if POLITE_REQUEST_RE.search(lowered):
        return False
    if QUESTION_RE.search(lowered):
        return True
    # В форме «Отменить запись?» пациент всё же просит предложить действие.
    if LEADING_REQUEST_RE.search(lowered):
        return False
    return "?" in lowered and not re.search(r"^\s*(?:на|в|к|у)\s", lowered)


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


BOOK_COMMANDS = frozenset(("запишите", "записывайте", "оформляйте"))
COMMANDS = (
    BOOK_COMMANDS,
    frozenset(("перенесите", "переносите")),
    frozenset(("отмените", "отменяйте")),
)


def conflicting_commands(tokens: list[str]) -> bool:
    return sum(bool(group.intersection(tokens)) for group in COMMANDS) > 1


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
    if not AGREE.issuperset(meaning):
        return "partial"
    if conflicting_commands(tokens):
        return "partial"
    if EXPLICIT_AGREE.intersection(tokens):
        return "yes"
    return "partial"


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
