"""Доля ошибочных слов (WER) на всех reference.tsv из data/asr. Запуск: make wer."""

import csv
import re
import sys
import time

from voice import config
from voice.asr import make_recognizer

REPORT = config.ROOT / "docs" / "wer.tsv"
HEADER = ["файл", "эталон", "распознано", "ошибок", "слов", "секунд"]


def words(text: str) -> list[str]:
    """Слова в нижнем регистре без пунктуации, «14:30» считается двумя словами."""
    return re.findall(r"\w+", text.lower())


def word_errors(expected: list[str], actual: list[str]) -> int:
    """Расстояние Левенштейна по словам: замены, вставки и пропуски."""
    previous = list(range(len(actual) + 1))
    for i, left in enumerate(expected, 1):
        current = [i]
        for j, right in enumerate(actual, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (left != right))
            )
        previous = current
    return previous[-1]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    recognizer = make_recognizer()
    rows = []
    errors = total = 0
    seconds = 0.0
    root = config.DATA / "asr"
    for reference in sorted(root.rglob("reference.tsv")):
        for line in reference.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            name, expected = line.split("\t", 1)
            path = reference.parent / name
            wav = path.read_bytes()
            started = time.perf_counter()
            actual = recognizer.transcribe(wav)
            spent = time.perf_counter() - started

            expected_words = words(expected)
            wrong = word_errors(expected_words, words(actual))
            errors += wrong
            total += len(expected_words)
            seconds += spent
            label = path.relative_to(root).as_posix()
            rows.append([label, expected, actual, wrong, len(expected_words), f"{spent:.2f}"])
            print(f"{label}  {spent:.2f} с  ошибок {wrong}/{len(expected_words)}  {actual}")

    if not total:
        raise SystemExit("В data/asr нет эталонов reference.tsv")
    wer = errors / total
    rows.append(["итого", "", f"WER {wer:.1%}", errors, total, f"{seconds:.2f}"])
    print(f"Итого: WER {wer:.1%}, ошибок {errors} из {total} слов, {seconds:.2f} с")

    REPORT.parent.mkdir(exist_ok=True)
    with REPORT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
