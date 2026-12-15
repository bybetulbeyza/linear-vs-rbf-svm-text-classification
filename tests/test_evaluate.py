import matplotlib

matplotlib.use("Agg")  # testte pencere açılmasın

import pytest

from src.evaluate import evaluate_model, plot_confusion_matrix


def test_perfect_prediction():
    y = ["sport", "tech", "politics"]
    assert evaluate_model(y, y) == {"accuracy": 1.0, "macro_f1": 1.0}


def test_known_values():
    y_true = ["a", "a", "b", "b"]
    y_pred = ["a", "b", "b", "b"]
    scores = evaluate_model(y_true, y_pred)
    assert scores["accuracy"] == 0.75
    # f1(a) = 2/3, f1(b) = 0.8 -> ortalama 0.733
    assert scores["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_plot_saved(tmp_path):
    path = tmp_path / "cm.png"
    plot_confusion_matrix(["a", "b"], ["a", "a"], ["a", "b"], "test", save_path=path)
    assert path.exists()
