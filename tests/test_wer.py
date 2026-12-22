import pytest

from scripts.wer import word_errors, words


def test_words_ignore_case_and_punctuation():
    assert words("Запишите меня, на 14:30.") == ["запишите", "меня", "на", "14", "30"]


@pytest.mark.parametrize(
    ("expected", "actual", "errors"),
    [
        ("болит зуб", "болит зуб", 0),
        ("болит зуб", "болит дуб", 1),
        ("болит зуб", "болит", 1),
        ("болит зуб", "у меня болит зуб", 2),
        ("болит зуб", "", 2),
    ],
)
def test_word_errors(expected, actual, errors):
    assert word_errors(words(expected), words(actual)) == errors
