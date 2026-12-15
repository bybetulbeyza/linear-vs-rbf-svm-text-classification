import time

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.evaluate import evaluate_model
from src.preprocessing import build_tfidf

# log ölçekte, küçük C = geniş margin, büyük C = train'e sıkı uyum
# rbf ile aynı aralık, 0.01'de cv f1 0.077 çıkıyordu o yüzden çıkardık
C_VALUES = [0.1, 1, 10, 100]


def run_experiment(X_train, X_test, y_train, y_test):
    strategies = {"ovr": OneVsRestClassifier, "ovo": OneVsOneClassifier}
    results = []
    best_model, best_cv_score = None, -1

    for name, wrapper in strategies.items():
        # tfidf pipeline'ın içinde -> cv'de her fold'un sadece train kısmına fit ediliyor
        pipe = Pipeline([
            ("tfidf", build_tfidf()),
            ("clf", wrapper(SVC(kernel="linear"))),
        ])
        # shuffle=True çünkü veri sınıf sırasına göre okunuyor
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid = GridSearchCV(pipe, {"clf__estimator__C": C_VALUES},
                            scoring="f1_macro", cv=cv, n_jobs=-1)
        grid.fit(X_train, y_train)

        start = time.perf_counter()
        y_pred = grid.best_estimator_.predict(X_test)
        predict_time = time.perf_counter() - start

        scores = evaluate_model(y_test, y_pred)
        results.append({
            "model": "linear",
            "strategy": name,
            "best_params": {"C": grid.best_params_["clf__estimator__C"]},
            "accuracy": scores["accuracy"],
            "macro_f1": scores["macro_f1"],
            # refit_time_ = en iyi C ile tüm train üzerinde son eğitimin süresi
            "train_time": grid.refit_time_,
            "predict_time": predict_time,
        })

        # en iyi modeli test'e göre değil cv skoruna göre seçiyoruz
        if grid.best_score_ > best_cv_score:
            best_cv_score = grid.best_score_
            best_model = grid.best_estimator_

    return results, best_model
