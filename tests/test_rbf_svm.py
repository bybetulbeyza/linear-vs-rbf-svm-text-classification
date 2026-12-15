from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier

from src.data import load_dataset, remove_duplicates, split_data
from src.rbf_svm import build_pipeline, run_experiment


def test_pipeline_strategy():
    assert isinstance(build_pipeline("ovr").named_steps["clf"], OneVsRestClassifier)
    assert isinstance(build_pipeline("ovo").named_steps["clf"], OneVsOneClassifier)
    assert build_pipeline("ovo").named_steps["clf"].estimator.kernel == "rbf"


def test_run_experiment_small():
    # tam deney uzun sürüyor, her sınıftan 20 haberle deniyoruz
    df = remove_duplicates(load_dataset())
    small = df.groupby("label").head(20).reset_index(drop=True)
    X_train, X_test, y_train, y_test = split_data(small)

    results, best_model = run_experiment(X_train, X_test, y_train, y_test, cv=3)

    assert [r["strategy"] for r in results] == ["ovr", "ovo"]
    assert set(results[0]["best_params"]) == {"C", "gamma"}
    for r in results:
        assert 0 <= r["accuracy"] <= 1
        assert r["train_time"] > 0
    assert len(best_model.predict(X_test)) == len(X_test)
