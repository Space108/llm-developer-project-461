"""Эмбеддинги вопросов через OpenAI-совместимый API (локально Ollama)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from openai import OpenAI

from voice import config

INSTRUCT = "Instruct: Найди типовой вопрос пациента стоматологии с тем же смыслом\nQuery: "


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    return OpenAI(
        base_url=config.EMBED_BASE_URL, api_key=config.LLM_API_KEY, timeout=10.0, max_retries=0
    )


def embed(texts: list[str]) -> np.ndarray:
    """Возвращает нормированные к длине 1 векторы для каждого текста."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    response = _client().embeddings.create(
        model=config.EMBED_MODEL,
        input=[INSTRUCT + text for text in texts],
    )
    vectors = np.array([item.embedding for item in response.data], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)
