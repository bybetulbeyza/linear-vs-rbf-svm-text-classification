from src.data import load_dataset, remove_duplicates, split_data
from src.rbf_svm import run_experiment


def test_run_experiment_small():
    # tam deney uzun sürüyor, her sınıftan 20 haberle deniyoruz
    df = remove_duplicates(load_dataset())
    small = df.groupby("label").head(20).reset_index(drop=True)
    X_train, X_test, y_train, y_test = split_data(small)

    results, best_model = run_experiment(X_train, X_test, y_train, y_test, cv=3)

    assert [r["strategy"] for r in results] == ["ovr", "ovo"]
    assert set(results[0]["best_params"]) == {"C", "gamma"}
    for r in results:
        assert r["model"] == "rbf"
        assert 0 <= r["accuracy"] <= 1
        assert r["train_time"] > 0
    assert len(best_model.predict(X_test)) == len(X_test)
