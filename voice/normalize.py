"""Нормализация текста перед синтезом речи (Piper).

Переводит даты, время, суммы, проценты, дроби и числа в слова, убирает разметку
и теги рассуждений <think>...</think>.
"""

from __future__ import annotations

import re

from num2words import num2words

MONTHS_GEN = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)
MONTHS_PATTERN = "|".join(MONTHS_GEN)


def _plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(n) % 100
    if 11 <= n <= 19:
        return many
    last = n % 10
    if last == 1:
        return one
    if 2 <= last <= 4:
        return few
    return many


def _replace_dot_date(match: re.Match[str]) -> str:
    day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return match.group(0)
    day_word = num2words(day, lang="ru", to="ordinal", case="genitive")
    month_word = MONTHS_GEN[month - 1]
    year_word = num2words(year, lang="ru", to="ordinal", case="genitive")
    return f"{day_word} {month_word} {year_word} года"


def _replace_day_month(match: re.Match[str]) -> str:
    day = int(match.group(1))
    month = match.group(2)
    if not (1 <= day <= 31):
        return match.group(0)
    day_word = num2words(day, lang="ru", to="ordinal", case="genitive")
    return f"{day_word} {month}"


def _replace_time(match: re.Match[str]) -> str:
    hours, minutes = int(match.group(1)), int(match.group(2))
    if not (0 <= hours <= 23 and 0 <= minutes <= 59):
        return match.group(0)
    hour_word = num2words(hours, lang="ru")
    if minutes == 0:
        return f"{hour_word} {_plural(hours, 'час', 'часа', 'часов')}"
    if minutes < 10:
        return f"{hour_word} ноль {num2words(minutes, lang='ru')}"
    return f"{hour_word} {num2words(minutes, lang='ru')}"


def _replace_time_genitive(match: re.Match[str]) -> str:
    """Время после «с», «до», «от», «после»: «с девяти часов», «до двадцати тридцати»."""
    preposition, hours, minutes = match.group(1), int(match.group(2)), int(match.group(3))
    if not (0 <= hours <= 23 and 0 <= minutes <= 59):
        return match.group(0)
    hour_word = num2words(hours, lang="ru", case="genitive")
    if minutes == 0:
        return f"{preposition} {hour_word} {'часа' if hours in (1, 21) else 'часов'}"
    zero = "ноль " if minutes < 10 else ""
    return f"{preposition} {hour_word} {zero}{num2words(minutes, lang='ru', case='genitive')}"


def _replace_range(match: re.Match[str]) -> str:
    start, end = (num2words(int(part), lang="ru", case="genitive") for part in match.groups())
    prefix = "С" if match.group(0)[0].isupper() else "с"
    return f"{prefix} {start} до {end}"


def _replace_rubles(match: re.Match[str]) -> str:
    raw = re.sub(r"[\s\u00a0]+", "", match.group(1))
    amount = int(raw)
    return f"{num2words(amount, lang='ru')} {_plural(amount, 'рубль', 'рубля', 'рублей')}"


def _replace_percent(match: re.Match[str]) -> str:
    raw = match.group(1).replace(",", ".")
    if "." in raw:
        whole, frac = raw.split(".", 1)
        words = f"{num2words(int(whole), lang='ru')} и {num2words(int(frac), lang='ru')}"
        return f"{words} процента"
    value = int(raw)
    return f"{num2words(value, lang='ru')} {_plural(value, 'процент', 'процента', 'процентов')}"


def _replace_decimal(match: re.Match[str]) -> str:
    whole, frac = int(match.group(1)), int(match.group(2))
    return f"{num2words(whole, lang='ru')} и {num2words(frac, lang='ru')}"


def _replace_integer(match: re.Match[str]) -> str:
    raw = re.sub(r"[\s\u00a0]+", "", match.group(0))
    return num2words(int(raw), lang="ru")


def normalize(text: str) -> str:
    """Готовит текст ответа к озвучке Piper: без цифр, знаков валют, процентов и разметки."""
    # 1. Блоки рассуждений LLM (<think>...</think>)
    result = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    # 1.5. Ударение в «стоит»: TTS без пометки читает стои́т вместо сто́ит (цена).
    result = re.sub(r"\bсто(ит|ят)\b", r"сто'\1", result, flags=re.IGNORECASE)
    result = result.replace("сто'", "сто\u0301")

    # 2. Простая markdown-разметка и переносы строк
    result = re.sub(r"^\s*#{1,6}\s+", "", result, flags=re.MULTILINE)
    result = re.sub(r"^\s*[-*•]\s+", "", result, flags=re.MULTILINE)
    result = re.sub(r"[*_`~]+", "", result)
    result = re.sub(r"[\r\n]+", " ", result)

    # 3. Даты DD.MM.YYYY (до отдельных чисел и дробей)
    result = re.sub(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b", _replace_dot_date, result)

    # 4. Даты «5 декабря»
    result = re.sub(
        rf"\b(\d{{1,2}})\s+({MONTHS_PATTERN})\b",
        _replace_day_month,
        result,
        flags=re.IGNORECASE,
    )

    # 5. Время HH:MM, после предлогов в родительном падеже; «с 9 до 20» без минут
    result = re.sub(
        r"\b(с|до|от|после)\s+(\d{1,2}):(\d{2})\b",
        _replace_time_genitive,
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"\bс\s+(\d{1,2})\s+до\s+(\d{1,2})\b(?![:.,]\d)",
        _replace_range,
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(r"\b(\d{1,2}):(\d{2})\b", _replace_time, result)

    # 6. Суммы в рублях: «3 500 ₽», «21 руб.», «1 200 рублей»
    result = re.sub(
        r"\b(\d{1,3}(?:[\s\u00a0]\d{3})+|\d+)\s*(?:₽|руб\.?(?!\w)|рублей\b|рубля\b|рубль\b)",
        _replace_rubles,
        result,
        flags=re.IGNORECASE,
    )

    # 7. Проценты
    result = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*%", _replace_percent, result)

    # 8. Дроби
    result = re.sub(r"\b(\d+)[.,](\d+)\b", _replace_decimal, result)

    # 9. Остальные числа (включая с пробелом в разрядах тысяч)
    result = re.sub(r"\b\d{1,3}(?:[\s\u00a0]\d{3})+\b|\b\d+\b", _replace_integer, result)

    # 10. Убрать лишние пробелы
    return re.sub(r"\s+", " ", result).strip()
