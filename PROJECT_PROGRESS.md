# Proje Takip

BBC haber verisi (5 sınıf) üzerinde SVM ile metin sınıflandırma. Linear ve RBF kernel, OvR ve OvO karşılaştırması.

İrem Yılmaz, Betül Beyza Demirel

## Görevler

Herkes kendi tablosunu güncelliyor.

### İrem

| Görev | Dosya | Durum |
|---|---|---|
| Veri okuma, kopyaları silme, train/test split | `src/data.py`, `tests/test_data.py` | bitti |
| EDA | `notebooks/01_eda.ipynb` | bitti |
| Linear SVM (C araması, OvR/OvO) | `src/linear_svm.py`, `tests/test_linear_svm.py` | bitti |
| main.py | `main.py` | bitti |
| Linear - RBF karşılaştırma | `notebooks/02_comparison.ipynb` | bitti |
| Rapor: veri, EDA, Linear SVM, karşılaştırma | | |

### Betül

| Görev | Dosya | Durum |
|---|---|---|
| Proje yapısı, veri, requirements | `data/raw/`, `requirements.txt` | bitti |
| Metin temizleme, TF-IDF | `src/preprocessing.py`, `tests/test_preprocessing.py` | bitti |
| Metrikler, confusion matrix | `src/evaluate.py`, `tests/test_evaluate.py` | bitti |
| RBF SVM (C ve gamma araması, OvR/OvO) | `src/rbf_svm.py`, `tests/test_rbf_svm.py` | bitti |
| Ortak grid search modülü | `src/svm_experiment.py`, `tests/test_svm_experiment.py` | bitti |
| Demo (Streamlit) | `app/app.py` | bitti |
| README | `README.md` | bitti |
| Rapor: TF-IDF, SVM/RBF teorisi, metrikler, sonuç | | |

Sunumu birlikte hazırlayacağız, birbirimizin kodunu da kontrol edeceğiz.

## Aldığımız kararlar

- 98 tane birebir aynı haber var, split'ten önce siliyoruz.
- Test %20, stratify ile, random_state=42.
- TF-IDF ve SVC aynı Pipeline'da, böylece TF-IDF sadece train'e fit ediliyor.
- İki kernel için de SVC kullanıyoruz ki tek fark kernel olsun.
- GridSearchCV, 5-fold StratifiedKFold, scoring f1_macro.
- OvR/OvO için OneVsRestClassifier ve OneVsOneClassifier.
- Bakılacaklar: accuracy, macro-F1, classification report, confusion matrix, eğitim/tahmin süresi.

## Fonksiyonlar

```python
# data.py
load_dataset(data_dir="data/raw")
remove_duplicates(df)
split_data(df, test_size=0.2, random_state=42)

# preprocessing.py
clean_text(text)
build_tfidf()

# evaluate.py
evaluate_model(y_true, y_pred)
plot_confusion_matrix(y_true, y_pred, labels, title, save_path=None)

# svm_experiment.py
build_pipeline(kernel, strategy)
run_grid_search(kernel, param_grid, X_train, X_test, y_train, y_test, cv=5)

# linear_svm.py / rbf_svm.py (run_grid_search'ü çağırıyor)
run_experiment(X_train, X_test, y_train, y_test)  # results, best_model
# results: ovr ve ovo için birer dict
# (model, strategy, best_params, accuracy, macro_f1, train_time, predict_time)
```

main.py sonuçları `results/` klasörüne, modelleri `models/` klasörüne kaydediyor. Demo bu modelleri kullandığı için önce main.py çalıştırılmalı.

## Teslim (30 Aralık, LMS)

- Repo public olmalı, README ve requirements.txt kökte olmalı.
- venv, cache ve model dosyaları repoya girmemeli.
- Yollar göreli olmalı.
- README'de Python sürümü, kurulum ve `python main.py` olmalı.
- Teslimden önce repoyu baştan klonlayıp README'ye göre çalıştırıp deneyeceğiz.

## Git

- Başlamadan önce `git pull`.
- Sadece kendi dosyalarımızı değiştiriyoruz.
- Push'tan önce `git pull --rebase` ve `python -m pytest`.
- Yeni paket lazım olursa requirements.txt'ye Betül ekliyor.

## Yapılanlar

| Tarih | Kim | Ne yapıldı |
|---|---|---|
| 03.12.2026 | Betül | Proje yapısı ve veri eklendi |
| 15.12.2026 | Betül | requirements ve görev dağılımı eklendi |
| 15.12.2026 | İrem | data.py ve testleri eklendi |
| 15.12.2026 | Betül | preprocessing.py ve testleri eklendi |
| 15.12.2026 | Betül | evaluate.py ve testleri eklendi, plan teslim koşullarına göre güncellendi |
| 15.12.2026 | İrem | EDA notebook'u eklendi |
| 15.12.2026 | Betül | rbf_svm.py ve testleri eklendi |
| 15.12.2026 | İrem | linear_svm.py ve testleri eklendi |
| 15.12.2026 | İrem | main.py eklendi |
| 15.12.2026 | Betül | Streamlit demo eklendi, requirements güncellendi |
| 15.12.2026 | Betül | README eklendi |
| 15.12.2026 | Betül | RBF gamma aralığına 0.001 eklendi |
| 15.12.2026 | İrem | Karşılaştırma notebook'u eklendi, results/ yeni gamma aralığıyla güncellendi |
| 15.12.2026 | Betül | linear_svm ve rbf_svm'deki ortak kod svm_experiment.py'ye taşındı |
