import time

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.evaluate import evaluate_model
from src.preprocessing import build_tfidf


def build_pipeline(kernel, strategy):
    # tfidf pipeline'ın içinde -> cv'de her fold'un sadece train kısmına fit ediliyor
    svm = SVC(kernel=kernel)
    if strategy == "ovr":
        clf = OneVsRestClassifier(svm)
    else:
        clf = OneVsOneClassifier(svm)
    return Pipeline([("tfidf", build_tfidf()), ("clf", clf)])


def run_grid_search(kernel, param_grid, X_train, X_test, y_train, y_test, cv=5):
    # shuffle=True çünkü veri sınıf sırasına göre okunuyor
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    grid = {f"clf__estimator__{k}": v for k, v in param_grid.items()}

    results = []
    best_model, best_cv = None, -1
    for strategy in ["ovr", "ovo"]:
        search = GridSearchCV(
            build_pipeline(kernel, strategy), grid, cv=folds, scoring="f1_macro", n_jobs=-1
        )
        search.fit(X_train, y_train)

        start = time.perf_counter()
        y_pred = search.predict(X_test)
        predict_time = time.perf_counter() - start

        results.append({
            "model": kernel,
            "strategy": strategy,
            "best_params": {k.split("__")[-1]: v for k, v in search.best_params_.items()},
            **evaluate_model(y_test, y_pred),
            # refit_time_ = en iyi parametrelerle tüm train üzerinde son eğitimin süresi
            "train_time": search.refit_time_,
            "predict_time": predict_time,
        })

        # en iyi modeli test'e göre değil cv skoruna göre seçiyoruz
        if search.best_score_ > best_cv:
            best_cv = search.best_score_
            best_model = search.best_estimator_

    return results, best_model
