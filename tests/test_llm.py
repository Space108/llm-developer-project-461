from types import SimpleNamespace

import pytest

from voice import llm


@pytest.mark.parametrize("generated, expected", [
    ("Да, картой оплатить можно.", llm.UNKNOWN),
    ("Цены на лечение начинаются с 500 ₽.", llm.UNKNOWN),
    ("Консультация стоит 1 200 ₽.", "Консультация стоит 1 200 ₽."),
    ("<think>думала</think>Консультация стоит 1 200 ₽.", "Консультация стоит 1 200 ₽."),
])
def test_answer_uses_only_known_facts(monkeypatch, generated, expected):
    def create(**kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=generated))],
            usage=SimpleNamespace(completion_tokens=10),
        )

    monkeypatch.setattr(
        llm, "_client", lambda: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
    )
    text, tokens = llm.answer(
        "Что известно?", "Консультация стоит 1 200 ₽.\nКлиника: Улыбка."
    )
    assert text == expected
    assert tokens == 10
