"""Ответы малой LLM (Ollama) через OpenAI-совместимый API."""

from __future__ import annotations

import re
import threading

from openai import OpenAI

from voice import config

_client_lock = threading.Lock()
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    with _client_lock:
        if _client is None:
            _client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
        return _client


def answer(question: str, facts: str) -> tuple[str, int]:
    """Возвращает (текст ответа, completion_tokens). Температура 0, seed фиксирован."""
    system = (
        "Ты голосовой ассистент стоматологической клиники. Отвечай пациенту по-русски "
        "в одном-двух коротких предложениях, без списков, разметки и markdown. "
        "Используй только сведения о клинике ниже. Не называй цены, диагнозы и лечение, "
        "которых нет в сведениях: если не знаешь, ответь одной полной фразой "
        "«Точную информацию уточнит администратор клиники».\n\n"
        f"Сведения о клинике:\n{facts}"
    )
    client = _get_client()
    response = client.chat.completions.create(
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
    return text, tokens
