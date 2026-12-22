from voice.actions import detect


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


def test_confirmation():
    from voice.actions import confirmation

    assert confirmation("Да.") == "yes"
    assert confirmation("Да, записывайте.") == "yes"
    assert confirmation("Да, подтверждаю.") == "yes"
    assert confirmation("Нет.") == "no"
    assert confirmation("Нет, спасибо.") == "no"
    assert confirmation("Не надо.") == "no"
    assert confirmation("The.") is None
    assert confirmation("Какой у клиники режим работы?") is None
