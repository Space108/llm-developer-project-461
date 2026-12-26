import re

from voice.normalize import normalize


def _has_no_digits_or_symbols(text: str) -> bool:
    return re.search(r"[0-9₽%]", text) is None


def test_normalize_cabinet_example():
    src = "Ждём вас 5 декабря в 09:00, приём стоит 3 500 ₽."
    out = normalize(src)
    assert out == (
        "Ждём вас пятого декабря в девять часов, приём сто́ит три тысячи пятьсот рублей."
    )
    assert _has_no_digits_or_symbols(out)


def test_normalize_dot_date_and_time():
    out = normalize("Запись на 23.01.2027 в 14:30.")
    assert "двадцать третьего января две тысячи двадцать седьмого года" in out
    assert "четырнадцать тридцать" in out
    assert _has_no_digits_or_symbols(out)


def test_normalize_rubles_agreement():
    assert normalize("1 ₽") == "один рубль"
    assert normalize("21 руб.") == "двадцать один рубль"
    assert normalize("22 ₽") == "двадцать два рубля"
    assert normalize("4 500 ₽") == "четыре тысячи пятьсот рублей"


def test_normalize_percent_and_decimal():
    out = normalize("Скидка 15% на снимок, доза 0.5 мг.")
    assert "пятнадцать процентов" in out
    assert "ноль и пять" in out
    assert _has_no_digits_or_symbols(out)


def test_normalize_strips_think_and_markdown():
    src = "<think>размышления</think>\n**Адрес:** ул. Лесная, дом 12."
    out = normalize(src)
    assert "<think>" not in out
    assert "**" not in out
    assert "двенадцать" in out
    assert _has_no_digits_or_symbols(out)


def test_normalize_empty_think():
    assert normalize("<think>\n\n</think>Мы открыты с 9:00 до 20:00.") == (
        "Мы открыты с девяти часов до двадцати часов."
    )


def test_normalize_time_after_prepositions():
    assert normalize("По будням с 9 до 20.") == "По будням с девяти до двадцати."
    assert normalize("Приходите после 14:30.") == "Приходите после четырнадцати тридцати."
    assert normalize("Ждём вас в 9:00.") == "Ждём вас в девять часов."


def test_normalize_stress_on_stoit():
    out = normalize("Сколько стоит чистка зубов?")
    assert "сто́ит" in out


def test_normalize_range_at_start():
    assert normalize("С 9 до 20.") == "С девяти до двадцати."
