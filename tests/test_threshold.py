import pytest

from scripts.tune_threshold import best_threshold


def test_best_threshold_picks_middle_of_best_interval():
    pairs = [
        ("price_cleaning", "price_cleaning", 0.80),
        ("hours", "hours", 0.76),
        (None, "address", 0.64),
        (None, "hours", 0.60),
    ]
    threshold, accuracy = best_threshold(pairs)
    assert accuracy == 1.0
    # Лучшие пороги на сетке 0.005: от 0.645 до 0.760, середина ~0.7025
    assert threshold == pytest.approx(0.7025, abs=0.001)


def test_best_threshold_rejects_wrong_template_match():
    pairs = [
        ("price_cleaning", "price_cleaning", 0.85),
        ("hours", "address", 0.80),  # чужая заготовка
        (None, "address", 0.55),
    ]
    threshold, accuracy = best_threshold(pairs)
    # Выше 0.55 и ниже 0.85: 2 из 3 верных (первая и третья)
    assert accuracy == pytest.approx(2 / 3)
    assert 0.55 < threshold <= 0.85


def test_best_threshold_empty_raises():
    with pytest.raises(ValueError):
        best_threshold([])
