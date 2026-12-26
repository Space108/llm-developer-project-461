"""Ответы малой LLM (Ollama) через OpenAI-совместимый API."""

from __future__ import annotations

import re
from functools import lru_cache

from openai import OpenAI

from voice import config

UNKNOWN = "Точную информацию уточнит администратор клиники."


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    return OpenAI(
        base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, timeout=30.0, max_retries=0
    )


def answer(question: str, facts: str) -> tuple[str, int]:
    """Возвращает (текст ответа, completion_tokens). Температура 0, seed фиксирован."""
    system = (
        "Ты голосовой ассистент стоматологической клиники. Отвечай пациенту по-русски "
        "в одном-двух коротких предложениях, без списков, разметки и markdown. "
        "Выбери только подходящую строку из сведений ниже, дословно. "
        "Если ни одна строка не отвечает на вопрос, не выдумывай, в том числе способы "
        "оплаты, цены, диагнозы и лечение. В этом случае ответь одной фразой "
        f"«{UNKNOWN}».\n\n"
        f"Сведения о клинике:\n{facts}"
    )
    response = _client().chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        temperature=0,
        seed=42,
        reasoning_effort="none",
    )
    text = (response.choices[0].message.content or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    tokens = response.usage.completion_tokens if response.usage else 0
    if not text:
        raise ValueError("Пустой ответ LLM")
    # Даже малая модель может проигнорировать промпт. Озвучиваем только
    # целую известную строку, а не сгенерированные догадки.
    known = {line.strip() for line in facts.splitlines() if line.strip()}
    if text not in known:
        text = UNKNOWN
    return text, tokens
