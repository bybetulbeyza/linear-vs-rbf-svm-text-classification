import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # grafikler sadece dosyaya kaydediliyor, pencere açılmasın

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.multiclass import OneVsRestClassifier

from src import linear_svm, rbf_svm
from src.data import load_dataset, remove_duplicates, split_data
from src.evaluate import plot_confusion_matrix

# yollar main.py'ye göre, başka klasörden çalıştırılınca da bozulmasın
ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"


def main():
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    df = remove_duplicates(load_dataset(ROOT / "data" / "raw"))
    X_train, X_test, y_train, y_test = split_data(df)
    labels = sorted(df["label"].unique())
    print(f"{len(df)} haber (kopyalar silindi), train: {len(X_train)}, test: {len(X_test)}")

    all_results = []
    for name, experiment in [("linear", linear_svm), ("rbf", rbf_svm)]:
        print(f"\n{name} SVM çalışıyor...")
        start = time.perf_counter()
        results, best_model = experiment.run_experiment(X_train, X_test, y_train, y_test)
        print(f"bitti ({time.perf_counter() - start:.0f} sn)")
        all_results += results

        # en iyi model cv skoruna göre seçildi, hangisi olduğunu dosyalarda da yazalım
        if isinstance(best_model.named_steps["clf"], OneVsRestClassifier):
            strategy = "ovr"
        else:
            strategy = "ovo"
        y_pred = best_model.predict(X_test)

        report = classification_report(y_test, y_pred, digits=4)
        print(f"en iyi model: {strategy}\n{report}")
        (RESULTS / f"{name}_classification_report.txt").write_text(
            f"{name} SVM ({strategy})\n\n{report}", encoding="utf-8")

        fig = plot_confusion_matrix(y_test, y_pred, labels, title=f"{name} SVM ({strategy})",
                                    save_path=RESULTS / f"{name}_confusion_matrix.png")
        plt.close(fig)

        # pipeline olarak kaydediliyor, tfidf de içinde -> demoda direkt predict
        joblib.dump(best_model, MODELS / f"{name}_svm.joblib")

    table = pd.DataFrame(all_results)
    table.to_csv(RESULTS / "results.csv", index=False)
    print("\nsonuçlar:")
    print(table.round(4).to_string(index=False))
    print(f"\nsonuçlar {RESULTS}, modeller {MODELS} klasörüne kaydedildi")


if __name__ == "__main__":
    main()
