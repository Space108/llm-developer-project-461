import pytest

from voice.actions import confirmation, detect


def test_detect_book():
    assert detect("Запишите меня к доктору Смирновой на 5 декабря в 14:30.") == "book"
    assert detect("Хочу записаться на приём.") == "book"
    assert detect("Запишите меня к ортодонту Кузнецову.") == "book"


def test_detect_cancel_beats_book():
    assert detect("Хочу отменить запись.") == "cancel"
    assert detect("Отмените, пожалуйста, мою запись.") == "cancel"


def test_detect_reschedule_beats_book():
    assert detect("Перенесите мою запись на 10 декабря.") == "reschedule"
    assert detect("Нужно перенести запись.") == "reschedule"


def test_detect_none_for_question():
    assert detect("Какой у клиники режим работы?") is None
    assert detect("Сколько стоит чистка зубов?") is None


@pytest.mark.parametrize("text", [
    "Ну да.", "Да, всё верно.",
    "Записывайте, пожалуйста.", "Да, отмените.", "Отменяйте.", "Да, меня устраивает.",
])
def test_confirmation_colloquial_yes(text):
    assert confirmation(text) == "yes"


@pytest.mark.parametrize("text", ["Давайте.", "Ага.", "Угу.", "Хорошо.", "Конечно.",
                                  "Хорошо, спасибо."])
def test_acknowledgement_is_not_explicit_consent(text):
    assert confirmation(text) == "partial"


@pytest.mark.parametrize("text", [
    "Да нет, не надо.", "Да нет.", "Да не надо.", "Ну нет.", "Не нужно.", "Не хочу.",
    "Да, не записывайте.", "Я передумал.", "Нет, не отменяйте.", "Не подходит.",
])
def test_confirmation_refusal(text):
    assert confirmation(text) == "no"


@pytest.mark.parametrize("text", [
    "Да, но лучше в другой день.", "Да подождите.", "Да, только не к Смирновой.",
    "Да, запишите к Иванову.", "Хорошо, я подумаю.", "Да, а сколько это стоит?",
])
def test_confirmation_with_addition_is_not_yes(text):
    assert confirmation(text) == "partial"


@pytest.mark.parametrize("text", [
    "Отмените мою запись.", "Спасибо.", "Мне нет сорока лет, подойдут ли брекеты?",
    "Не хочу ставить пломбу, что делать?", "Пока не знаю.", "",
])
def test_confirmation_skips_other_phrases(text):
    assert confirmation(text) is None


def test_confirmation():
    assert confirmation("Да.") == "yes"
    assert confirmation("Да, записывайте.") == "yes"
    assert confirmation("Да, подтверждаю.") == "yes"
    assert confirmation("Нет.") == "no"
    assert confirmation("Нет, спасибо.") == "no"
    assert confirmation("Не надо.") == "no"
    assert confirmation("The.") is None
    assert confirmation("Какой у клиники режим работы?") is None


@pytest.mark.parametrize("text", [
    "Расскажите про оплату",
    "Цена консультации",
    "А лечить зубы больно",
    "Больно ли лечить зубы",
    "Сколько стоит записаться к ортодонту?",
    "Как отменить запись?",
])
def test_information_requests_are_questions_without_punctuation(text):
    from voice.actions import is_question

    assert is_question(text)


@pytest.mark.parametrize("text", [
    "Можно ли записаться к Кузнецову?",
    "Можно записаться на приём",
    "Подскажите, можно ли перенести запись?",
    "Могу ли отменить запись?",
    "У меня болит зуб",
    "Хочу записаться на удаление зуба",
])
def test_appointment_requests_are_not_information_questions(text):
    from voice.actions import is_question

    assert not is_question(text)


@pytest.mark.parametrize("text", [
    "А вы в субботу работаете",
    "А Кузнецов в субботу принимает",
    "Запись у Кузнецова в субботу работает",
])
def test_questions_with_schedule_words_are_not_requests(text):
    from voice.actions import is_question

    assert is_question(text)


@pytest.mark.parametrize("text", [
    "Отменить запись не надо",
    "Я не хочу отменять запись к Смирновой",
    "Не записывайте меня на 8 декабря",
    "Не надо переносить запись на завтра",
    "Переносить запись не нужно",
])
def test_refusal_of_specific_action(text):
    assert confirmation(text) == "no"


@pytest.mark.parametrize("text, kind", [
    ("Да, записывайте", "book"),
    ("Можете ли меня записать?", "book"),
    ("Нет, лучше запишите к Иванову", "book"),
    ("Хочу перенести запись", "reschedule"),
    ("А запись в субботу у Кузнецова", None),
    ("Я хочу узнать о записи", None),
    ("В субботу работаете", None),
])
def test_request_kind_requires_explicit_intent(text, kind):
    from voice.actions import request_kind

    assert request_kind(text) == kind
