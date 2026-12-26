from datetime import date, time

from voice.slots import parse

DOCTORS = [
    {"id": "smirnova", "name": "Анна Сергеевна Смирнова", "surname": "Смирнова",
     "specialty": "терапевт"},
    {"id": "ivanov", "name": "Пётр Олегович Иванов", "surname": "Иванов",
     "specialty": "хирург"},
    {"id": "kuznetsov", "name": "Дмитрий Андреевич Кузнецов", "surname": "Кузнецов",
     "specialty": "ортодонт"},
    {"id": "orlova", "name": "Мария Викторовна Орлова", "surname": "Орлова",
     "specialty": "гигиенист"},
]

TODAY = date(2026, 12, 1)  # вторник


def test_parse_full_example():
    slots = parse(
        "Запишите меня к доктору Смирновой на 5 декабря в 14:30.",
        DOCTORS,
        TODAY,
    )
    assert slots.doctor_id == "smirnova"
    assert slots.day == date(2026, 12, 5)
    assert slots.at == time(14, 30)


def test_parse_surname_cases():
    assert parse("Запишите меня к доктору Смирновой.", DOCTORS, TODAY).doctor_id == "smirnova"
    assert parse("Запишите меня к Иванову.", DOCTORS, TODAY).doctor_id == "ivanov"
    assert parse("Запишите меня к врачу Иванову.", DOCTORS, TODAY).doctor_id == "ivanov"
    assert parse("К ортодонту Кузнецову.", DOCTORS, TODAY).doctor_id == "kuznetsov"
    assert parse("Запишите к Орловой.", DOCTORS, TODAY).doctor_id == "orlova"


def test_parse_specialty():
    assert parse("Запишите меня к ортодонту.", DOCTORS, TODAY).doctor_id == "kuznetsov"
    assert parse("Запишите меня к хирургу.", DOCTORS, TODAY).doctor_id == "ivanov"
    assert parse("Запишите меня к терапевту.", DOCTORS, TODAY).doctor_id == "smirnova"
    assert parse("Запишите меня к гигиенисту.", DOCTORS, TODAY).doctor_id == "orlova"


def test_parse_relative_days():
    assert parse("Запишите меня на сегодня.", DOCTORS, TODAY).day == date(2026, 12, 1)
    assert parse("Запишите меня на завтра.", DOCTORS, TODAY).day == date(2026, 12, 2)
    assert parse("Запишите меня послезавтра.", DOCTORS, TODAY).day == date(2026, 12, 3)


def test_parse_weekdays():
    assert parse("Запишите меня в среду.", DOCTORS, TODAY).day == date(2026, 12, 2)
    assert parse("Запишите меня в пятницу.", DOCTORS, TODAY).day == date(2026, 12, 4)
    assert parse("Запишите меня на субботу.", DOCTORS, TODAY).day == date(2026, 12, 5)
    assert parse("Запишите меня на понедельник.", DOCTORS, TODAY).day == date(2026, 12, 7)


def test_parse_move_takes_new_date():
    slots = parse("Перенесите мой приём с понедельника на среду.", DOCTORS, TODAY)
    assert slots.day == date(2026, 12, 2)
    slots = parse("Перенесите с 5 декабря в 14:30 на 10 декабря в 11:00.", DOCTORS, TODAY)
    assert (slots.day, slots.at) == (date(2026, 12, 10), time(11, 0))


def test_parse_time_of_day_words():
    assert parse("На 7 декабря в 10 утра.", DOCTORS, TODAY).at == time(10, 0)
    assert parse("На 7 декабря в 5 вечера.", DOCTORS, TODAY).at == time(17, 0)
    assert parse("На 7 декабря в 14:30.", DOCTORS, TODAY).at == time(14, 30)


def test_parse_past_date_does_not_guess_next_year():
    slots = parse("Запишите меня на 30 ноября.", DOCTORS, TODAY)
    assert slots.day is None
    assert slots.bad_date
    assert parse("На 30 ноября 2027 года.", DOCTORS, TODAY).day == date(2027, 11, 30)
    assert parse("На 30.11.2026.", DOCTORS, TODAY).bad_date


def test_parse_future_date_this_year():
    slots = parse("Запишите меня на 20 декабря.", DOCTORS, TODAY)
    assert slots.day == date(2026, 12, 20)


def test_parse_invalid_date_is_empty():
    slots = parse("На 32 декабря.", DOCTORS, TODAY)
    assert slots.day is None


def test_parse_incomplete_request():
    slots = parse("Хочу записаться на приём.", DOCTORS, TODAY)
    assert slots.doctor_id is None
    assert slots.day is None
    assert slots.at is None


def test_parse_without_time():
    slots = parse("Запишите меня к доктору Смирновой на 6 декабря.", DOCTORS, TODAY)
    assert slots.doctor_id == "smirnova"
    assert slots.day == date(2026, 12, 6)
    assert slots.at is None


def test_parse_complaints_and_pain():
    slots = parse("У меня болит зуб.", DOCTORS, TODAY, use_complaints=True)
    assert slots.doctor_id == "smirnova"
    assert slots.specialty_by_complaint == "терапевт"
    assert slots.pain is True

    slots = parse("Болит зуб мудрости.", DOCTORS, TODAY, use_complaints=True)
    assert slots.doctor_id == "ivanov"
    assert slots.specialty_by_complaint == "хирург"
    assert slots.pain is True

    slots = parse("Хочу записаться на чистку зубов.", DOCTORS, TODAY, use_complaints=True)
    assert slots.doctor_id == "orlova"
    assert slots.specialty_by_complaint == "гигиенист"
    assert slots.pain is False

    slots = parse("На 32 декабря.", DOCTORS, TODAY, use_complaints=True)
    assert slots.day is None
    assert slots.bad_date is True


def test_parse_ordinal_and_colloquial_time():
    assert parse("7-го декабря в 4 часа", DOCTORS, TODAY).day == date(2026, 12, 7)
    assert parse("7-го декабря в 4 часа", DOCTORS, TODAY).at == time(16, 0)
    assert parse("в 4 утра", DOCTORS, TODAY).at == time(4, 0)
    assert parse("в 04:00", DOCTORS, TODAY).at == time(4, 0)


def test_invalid_calendar_date_is_not_rolled_over():
    assert parse("На 30 февраля.", DOCTORS, TODAY).bad_date
    assert parse("На 30 февраля.", DOCTORS, TODAY).day is None
    assert parse("На 7 декабря в 25:61.", DOCTORS, TODAY).bad_time


def test_invalid_spoken_hour_is_not_treated_as_missing():
    for utterance in (
        "На 7 декабря в 25 часов", "На 7 декабря в 24",
        "На 7 декабря в 99 утра", "На 7 декабря в 4:99",
    ):
        slots = parse(utterance, DOCTORS, TODAY)
        assert slots.at is None
        assert slots.bad_time
    assert not parse("На 7 декабря", DOCTORS, TODAY).bad_time
    assert parse("На 7 декабря в 4 часа", DOCTORS, TODAY).at == time(16, 0)


def test_reschedule_ordinal_and_numeric_dates_take_destination():
    for text in (
        "Перенесите с 7-го декабря на 10-е декабря",
        "Перенесите с 07.12.2026 на 10.12.2026",
        "Перенесите с 7-го декабря в 11:00 на 10-е декабря в 12:30",
    ):
        result = parse(text, DOCTORS, TODAY)
        assert result.day == date(2026, 12, 10)
    assert result.at == time(12, 30)
    assert parse("Перенесите с 7 декабря на 30 февраля", DOCTORS, TODAY).bad_date


def test_weekday_is_not_a_prefix_of_unrelated_words():
    assert parse("Средства оплаты", DOCTORS, TODAY).day is None


def test_short_numeric_year_is_explicit_and_never_ignored():
    assert parse("На 7.12.27", DOCTORS, TODAY).day == date(2027, 12, 7)
    assert parse("На 30.11.26", DOCTORS, TODAY).bad_date
    assert parse("На 7.12.2", DOCTORS, TODAY).bad_date
    assert parse("Перенесите с 7.12.26 на 10.12.27", DOCTORS, TODAY).day == date(2027, 12, 10)


def test_colon_time_with_meridiem():
    assert parse("В 4:30 дня", DOCTORS, TODAY).at == time(16, 30)
    assert parse("В 5:15 вечера", DOCTORS, TODAY).at == time(17, 15)
    assert parse("В 4:30 утра", DOCTORS, TODAY).at == time(4, 30)
    assert parse("В 25:30 дня", DOCTORS, TODAY).bad_time
