# Linear vs RBF SVM ile Metin Sınıflandırma

BBC haber veri setindeki metinleri 5 sınıfa (business, entertainment, politics, sport, tech) ayırıyoruz. Linear ve RBF kernel SVM'i, ayrıca OvR ve OvO stratejilerini karşılaştırıyoruz.

İstinye Üniversitesi, MTH016 Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği dersi projesi.

## Gereksinimler

- Python 3.11+ (3.11, 3.13 ve 3.14 ile denendi)
- Harici sistem bağımlılığı yok
- Ortam değişkeni veya API anahtarı gerekmiyor

## Kurulum

```bash
git clone https://github.com/bybetulbeyza/linear-vs-rbf-svm-text-classification.git
cd linear-vs-rbf-svm-text-classification

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Veri

Veri seti repoda `data/raw/` klasöründe, ayrıca indirmeye gerek yok. Kaynak: http://mlg.ucd.ie/datasets/bbc.html

## Çalıştırma

Komutlar proje klasöründen çalıştırılmalı.

```bash
python main.py
```

Linear ve RBF modellerini eğitip test eder (bilgisayara göre 4–15 dakika sürüyor). Sonuçlar `results/` klasörüne, modeller `models/` klasörüne kaydedilir.

Demo (önce `main.py` çalıştırılmış olmalı):

```bash
streamlit run app/app.py
```

Testler:

```bash
python -m pytest
```

Notebook'lar (`02_comparison` için önce `main.py` çalıştırılmış olmalı):

```bash
jupyter notebook notebooks/
```

## Proje yapısı

```
main.py               deneyi çalıştırır
app/app.py            streamlit demo
src/data.py           veri okuma, kopyaları silme, train/test split
src/preprocessing.py  metin temizleme, tf-idf
src/evaluate.py       metrikler, confusion matrix
src/svm_experiment.py iki kernel için ortak grid search
src/linear_svm.py     linear svm parametreleri
src/rbf_svm.py        rbf svm parametreleri
notebooks/            eda ve karşılaştırma
tests/                testler
```

## Sonuçlar

| Model | Strateji | Parametreler | Accuracy | Macro-F1 |
|---|---|---|---|---|
| Linear | OvR | C=10 | 0.9836 | 0.9826 |
| Linear | OvO | C=10 | 0.9859 | 0.9854 |
| RBF | OvR | C=10, gamma=0.1 | 0.9836 | 0.9826 |
| RBF | OvO | C=100, gamma=0.01 | 0.9859 | 0.9854 |

## Ekip

| Öğrenci No | Ad Soyad |
|---|---|
| 2309011122 | İrem Yılmaz |
| 2309011029 | Betül Beyza Demirel |
