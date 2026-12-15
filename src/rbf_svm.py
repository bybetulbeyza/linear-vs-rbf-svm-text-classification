import time

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.evaluate import evaluate_model
from src.preprocessing import build_tfidf

# tf-idf vektörleri normalize, iki haber arası uzaklığın karesi 0-2 arasında
# o yüzden gamma için 0.001-10 aralığına bakıyoruz
PARAM_GRID = {"C": [0.1, 1, 10, 100], "gamma": [0.001, 0.01, 0.1, 1, 10]}


def build_pipeline(strategy):
    svm = SVC(kernel="rbf")
    if strategy == "ovr":
        clf = OneVsRestClassifier(svm)
    else:
        clf = OneVsOneClassifier(svm)
    return Pipeline([("tfidf", build_tfidf()), ("clf", clf)])


def run_experiment(X_train, X_test, y_train, y_test, cv=5):
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    grid = {f"clf__estimator__{k}": v for k, v in PARAM_GRID.items()}

    results = []
    best_model, best_cv = None, -1
    for strategy in ["ovr", "ovo"]:
        search = GridSearchCV(
            build_pipeline(strategy), grid, cv=folds, scoring="f1_macro", n_jobs=-1
        )
        search.fit(X_train, y_train)

        start = time.perf_counter()
        y_pred = search.predict(X_test)
        predict_time = time.perf_counter() - start

        params = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
        results.append({
            "model": "rbf",
            "strategy": strategy,
            "best_params": params,
            **evaluate_model(y_test, y_pred),
            "train_time": search.refit_time_,
            "predict_time": predict_time,
        })

        # test skoruna göre değil cv skoruna göre seçiyoruz
        if search.best_score_ > best_cv:
            best_cv = search.best_score_
            best_model = search.best_estimator_

    return results, best_model
