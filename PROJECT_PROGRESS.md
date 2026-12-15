# Proje İlerleme ve Görev Dağılımı

**Konu:** BBC haber metinlerinin (5 sınıf) SVM ile sınıflandırılması; Linear ve RBF kernel ile OvR ve OvO stratejilerinin karşılaştırılması.

**Ekip:** İrem Yılmaz, Betül Beyza Demirel

## Görev Dağılımı

Her kişi yalnızca kendi bölümündeki satırları günceller.

### İrem Yılmaz

| # | Görev | Dosyalar | Durum |
|---|---|---|---|
| İ1 | Veri okuma, kopya temizliği, train/test bölme | `src/data.py`, `tests/test_data.py` | ✅ |
| İ2 | Keşifsel veri analizi (sınıf dağılımı, metin uzunlukları, kopyalar) | `notebooks/01_eda.ipynb` | ⬜ |
| İ3 | Linear SVM: C araması, OvR / OvO karşılaştırması | `notebooks/02_linear_svm.ipynb`, `results/linear_*` | ⬜ |
| İ4 | Linear ve RBF sonuçlarının karşılaştırılması ve yorumu | `notebooks/04_comparison.ipynb` | ⬜ |
| İ5 | Betül'ün kodunun incelenmesi | — | ⬜ |

### Betül Beyza Demirel

| # | Görev | Dosyalar | Durum |
|---|---|---|---|
| B0 | Proje yapısı, ham veri, bağımlılıklar | `data/raw/`, `requirements.txt` | ✅ |
| B1 | Metin temizleme ve TF-IDF ayarları | `src/preprocessing.py`, `tests/test_preprocessing.py` | ✅ |
| B2 | Değerlendirme metrikleri ve confusion matrix | `src/evaluate.py`, `tests/test_evaluate.py` | ⬜ |
| B3 | RBF SVM: C × gamma araması, OvR / OvO karşılaştırması | `notebooks/03_rbf_svm.ipynb`, `results/rbf_*` | ⬜ |
| B4 | README: kurulum, yöntem, sonuçlar | `README.md` | ⬜ |
| B5 | İrem'in kodunun incelenmesi | — | ⬜ |

Durum: ⬜ başlanmadı · 🟨 devam ediyor · ✅ tamamlandı

## Ortak Kararlar

- Birebir aynı haberler (98 adet) veri bölünmeden önce silinir.
- Test oranı %20, `stratify` ile sınıf oranları korunur, `random_state=42`.
- TF-IDF ve model aynı `Pipeline` içinde; vectorizer yalnızca eğitim verisine fit edilir.
- İki kernel için de `SVC` kullanılır, böylece karşılaştırmada tek fark kernel olur.
- Hiperparametre araması: `GridSearchCV`, 5 katlı `StratifiedKFold`, skor `f1_macro`.
- OvR / OvO: aynı `SVC` modeli `OneVsRestClassifier` ve `OneVsOneClassifier` ile sarılır.
- Raporlanan metrikler: accuracy, macro-F1, sınıf bazlı sonuçlar, confusion matrix, eğitim ve tahmin süresi.

## Ortak Fonksiyonlar

```python
# src/data.py (İrem)
load_dataset(data_dir="data/raw")            # DataFrame: text, label
remove_duplicates(df)
split_data(df, test_size=0.2, random_state=42)  # X_train, X_test, y_train, y_test

# src/preprocessing.py (Betül)
clean_text(text)
build_tfidf()                                # TfidfVectorizer

# src/evaluate.py (Betül)
evaluate_model(y_true, y_pred)               # accuracy, macro_f1
plot_confusion_matrix(y_true, y_pred, labels, title, save_path=None)
```

## Çalışma Düzeni

- Çalışmaya başlamadan önce `git pull`.
- Herkes yalnızca kendi dosyalarını değiştirir.
- Push öncesi: `git pull --rebase`, ardından `python -m pytest`; testler geçmeden push yapılmaz.
- Notebook'lar baştan sona çalışır durumda commit edilir.

## İlerleme Kaydı

| Tarih | Kişi | Yapılan |
|---|---|---|
| 03.12.2026 | Betül | Proje klasör yapısı ve ham veri eklendi |
| 15.12.2026 | Betül | Bağımlılıklar ve görev dağılımı eklendi |
| 15.12.2026 | İrem | Veri okuma, kopya temizliği ve train/test bölme (`src/data.py`) ile testleri eklendi |
| 15.12.2026 | Betül | Metin temizleme ve TF-IDF ayarları (`src/preprocessing.py`) ile testleri eklendi |
