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
    if re.search(r"запиш|записа|записыва|запись|бронир", lowered):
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
    r"режим работы|часы работы|работаете|работает|принимаете|принимает|"
    r"не больно|больно ли|сколько|поч[её]м|почему|зачем)\b"
    r"|\b(?:лечить|сверлить|удалять|ставить|лечени\w*|удалени\w*|укол\w*)\b"
    r"[^.!?]*\bбольно\b"
    r"|\bбольно\b[^.!?]*"
    r"\b(?:лечить|сверлить|удалять|ставить|лечени\w*|удалени\w*|укол\w*)\b"
)
QUESTION_RE = re.compile(
    r"\b(?:как(?:ой|ая|ое|ие|ова)?|где|когда|можно ли|ли|"
    r"расскажите|объясните|подскажите)\b"
)
# Только явная просьба запускает поиск. Наличие слова «запись» или
# имени врача само по себе не означает намерение изменить расписание.
REQUEST_RE = re.compile(
    r"^(?:(?:да|нет|ну|лучше|тогда|пожалуйста|я|мне|меня|подскажите|скажите)[, ]+)*"
    r"(?:(?:хочу|хотел бы|хотела бы|нужно|надо|можно(?: ли)?|могу(?: ли)?|"
    r"можете(?: ли)?|могли бы|не могли бы|хотелось бы|давайте)"
    r"(?:\s+(?:мне|меня|я|вы))?[, ]+)?"
    r"(?:(?P<book>запиш(?:ите|ете|ешь|и)|запис(?:ать(?:ся)?|ывайте|ываться)|бронировать)"
    r"|(?P<reschedule>перенес(?:ите|ти)|переносите)"
    r"|(?P<cancel>отмен(?:ить|ите|яйте)))\b"
)


def request_kind(text: str) -> str | None:
    lowered = text.lower().replace("ё", "е").strip()
    match = REQUEST_RE.search(lowered)
    return match.lastgroup if match else None


def is_question(text: str) -> bool:
    lowered = text.lower().replace("ё", "е").strip()
    if PAYMENT_RE.search(lowered) or INFO_RE.search(lowered):
        return True
    # Вежливый вопрос-просьба «можно ли записаться?» — это новый запрос.
    if request_kind(lowered) is not None:
        return False
    if QUESTION_RE.search(lowered):
        return True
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


BOOK_COMMANDS = frozenset((
    "запишите", "записывайте", "оформляйте", "записаться", "записать",
))
COMMANDS = (
    BOOK_COMMANDS,
    frozenset(("перенесите", "переносите", "перенести")),
    frozenset(("отмените", "отменяйте", "отменить")),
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
    # Отрицание действия может стоять до или после него. Дополнительные
    # врач, дата и причина не превращают отказ в новую просьбу.
    text = " ".join(tokens)
    if detect(text) is not None and (
        re.search(
            r"\bне\s+(?:надо|нужно|хочу|буду|стоит|следует|"
            r"запиш\w*|запис\w*|перенес\w*|перенос\w*|отмен\w*)\b",
            text,
        )
        or re.search(r"\b(?:отмен\w*|перенес\w*|перенос\w*|запис\w*)\b.*"
            r"\bне (?:надо|нужно|стоит|следует|хочу|буду)\b", text)
    ):
        return True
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
