"""Каталог заготовок: поиск ближайшего типового вопроса по косинусной близости."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from voice import config
from voice.embeddings import embed as default_embed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Item:
    id: str
    answer: str | None  # None: готового ответа нет, похожие вопросы отвечает LLM
    examples: tuple[str, ...]


@dataclass(frozen=True)
class Match:
    item: Item | None
    score: float


class Catalog:
    def __init__(
        self,
        path: Path | str | None = None,
        threshold: float | None = None,
        embed_fn: Callable[[list[str]], np.ndarray] = default_embed,
    ) -> None:
        catalog_path = Path(path) if path is not None else config.DATA / "catalog.yaml"
        raw = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
        self.items: list[Item] = [
            Item(id=entry["id"], answer=entry["answer"], examples=tuple(entry["examples"]))
            for entry in raw
        ]
        self.threshold = config.MATCH_THRESHOLD if threshold is None else threshold
        self._embed = embed_fn

        self._example_items: list[Item] = []
        examples: list[str] = []
        for item in self.items:
            for example in item.examples:
                self._example_items.append(item)
                examples.append(example)
        self._examples = examples
        try:
            self._vectors = self._embed(examples)
        except Exception:
            logger.exception("Эмбеддинги недоступны при запуске")
            self._vectors = None

    def scores(self, texts: list[str]) -> list[tuple[Item, float]]:
        """Для каждого текста возвращает ближайшую заготовку и её близость."""
        if not texts:
            return []
        if self._vectors is None:
            self._vectors = self._embed(self._examples)
        query_vectors = self._embed(texts)
        similarities = query_vectors @ self._vectors.T
        result: list[tuple[Item, float]] = []
        for row in similarities:
            best_idx = int(np.argmax(row))
            result.append((self._example_items[best_idx], float(row[best_idx])))
        return result

    def match(self, text: str) -> Match:
        """Возвращает заготовку, если близость не ниже порога, иначе Match(None, score)."""
        item, score = self.scores([text])[0]
        if score >= self.threshold and item.answer is not None:
            return Match(item=item, score=score)
        return Match(item=None, score=score)
