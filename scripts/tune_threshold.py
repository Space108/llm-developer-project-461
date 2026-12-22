"""Подбор порога близости заготовок на data/intents.yaml. Запуск: make threshold."""

from __future__ import annotations

import sys

import yaml

from voice import config
from voice.catalog import Catalog


def best_threshold(pairs: list[tuple[str | None, str | None, float]]) -> tuple[float, float]:
    """Подбирает порог по парам (expected_id | None, found_id | None, score).

    found_id пустой, если ближайшая запись каталога без готового ответа.

    Перебирает пороги от 0.3 до 0.95 с шагом 0.005. Если лучших порогов несколько,
    возвращает середину интервала и долю верных ответов.
    """
    if not pairs:
        raise ValueError("Пустой список пар для подбора порога")

    candidates = [round(0.3 + i * 0.005, 4) for i in range(131)]
    best_acc = -1.0
    best_values: list[float] = []

    for threshold in candidates:
        correct = sum(
            1
            for expected, found, score in pairs
            if (found if score >= threshold else None) == expected
        )
        acc = correct / len(pairs)
        if acc > best_acc:
            best_acc = acc
            best_values = [threshold]
        elif acc == best_acc:
            best_values.append(threshold)

    middle = round((best_values[0] + best_values[-1]) / 2, 4)
    return middle, best_acc


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    intents = yaml.safe_load((config.DATA / "intents.yaml").read_text(encoding="utf-8"))
    catalog = Catalog()
    texts = [entry["text"] for entry in intents]
    found_list = catalog.scores(texts)

    pairs: list[tuple[str | None, str | None, float]] = []
    for entry, (item, score) in zip(intents, found_list, strict=True):
        expected = entry["expected"]
        pairs.append((expected, item.id if item.answer is not None else None, score))
        exp_label = expected if expected is not None else "null"
        print(f"{score:.3f}  найдено: {item.id:<18}  ожидалось: {exp_label:<18}  {entry['text']}")

    threshold, accuracy = best_threshold(pairs)
    positives = [
        score
        for expected, found, score in pairs
        if expected is not None and found == expected
    ]
    negatives = [
        score for expected, found, score in pairs if expected is None and found is not None
    ]

    print()
    print(f"Лучший порог: {threshold:.3f}, верных: {accuracy:.1%}")
    if positives and negatives:
        min_pos = min(positives)
        max_neg = max(negatives)
        print(
            f"Края: мин. свой {min_pos:.3f} (запас {min_pos - threshold:+.3f}), "
            f"макс. чужой {max_neg:.3f} (запас {threshold - max_neg:+.3f})"
        )

    config.THRESHOLD_FILE.write_text(f"{threshold:.3f}\n", encoding="utf-8")
    print(f"Записано в {config.THRESHOLD_FILE.relative_to(config.ROOT).as_posix()}")


if __name__ == "__main__":
    main()
