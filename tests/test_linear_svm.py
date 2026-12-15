import pytest

from src.data import load_dataset, remove_duplicates, split_data
from src.linear_svm import C_VALUES, run_experiment

KEYS = {"model", "strategy", "best_params", "accuracy", "macro_f1",
        "train_time", "predict_time"}


@pytest.fixture(scope="module")
def experiment():
    df = remove_duplicates(load_dataset())
    # tüm veriyle uzun sürüyor, test için her sınıftan 40 haber yeterli
    df = df.groupby("label").head(40)
    X_train, X_test, y_train, y_test = split_data(df)
    results, best_model = run_experiment(X_train, X_test, y_train, y_test)
    return results, best_model, X_test


def test_ovr_and_ovo_results(experiment):
    results, _, _ = experiment
    assert [r["strategy"] for r in results] == ["ovr", "ovo"]
    for r in results:
        assert set(r) == KEYS
        assert r["model"] == "linear"
        assert r["best_params"]["C"] in C_VALUES


def test_scores_in_range(experiment):
    results, _, _ = experiment
    for r in results:
        assert 0 <= r["accuracy"] <= 1
        assert 0 <= r["macro_f1"] <= 1
        assert r["train_time"] > 0 and r["predict_time"] > 0


def test_best_model_predicts(experiment):
    _, best_model, X_test = experiment
    assert len(best_model.predict(X_test)) == len(X_test)
