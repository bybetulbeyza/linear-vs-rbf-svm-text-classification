# Linear vs RBF SVM ile Metin Sınıflandırma

BBC haber veri setindeki metinleri 5 sınıfa (business, entertainment, politics, sport, tech) ayırıyoruz. Metinler TF-IDF ile vektörleştiriliyor; Linear ve RBF kernel SVM'i, ayrıca çok sınıflı problem için OvR ve OvO stratejilerini karşılaştırıyoruz. Proje bir Streamlit demo arayüzü de içeriyor.

İstinye Üniversitesi, MTH016 Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği dersi projesi.

## Ön Koşullar

- **Python:** `3.11` veya üzeri (3.11, 3.13 ve 3.14 ile denendi)
- **Git:** Depoyu klonlamak için kurulu olmalıdır
- **Ek Sistem Bağımlılıkları:** Yok

## Kurulum

1. Depoyu klonlayın ve proje dizinine girin:
   ```bash
   git clone https://github.com/bybetulbeyza/linear-vs-rbf-svm-text-classification.git
   cd linear-vs-rbf-svm-text-classification
   ```

2. Sanal ortam oluşturun ve aktifleştirin:
   ```bash
   python -m venv .venv
   ```
   - **Linux / macOS:**
     ```bash
     source .venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```bash
     .venv\Scripts\Activate.ps1
     ```

3. Gerekli Python paketlerini yükleyin:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Ortam değişkenleri: Gerekmiyor. Proje API anahtarı veya `.env` dosyası kullanmıyor.

## Veri ve Model Hazırlığı

- Veri seti repoda `data/raw/` klasöründe, ayrıca indirmeye gerek yok (kaynak: http://mlg.ucd.ie/datasets/bbc.html).
- Ayrı bir veri hazırlama betiği yok; kopyaların silinmesi ve train/test bölmesi `main.py` içinde yapılıyor.
- Model dosyaları repoda yok, `main.py` çalıştırıldığında `models/` klasörüne kaydediliyor.

## Çalıştırma

Komutlar proje klasöründen çalıştırılmalı.

Deneyi çalıştırmak için:

```bash
python main.py
```

Beklenen çıktı (bilgisayara göre 4–15 dakika sürüyor):
- Konsolda her model için classification report ve sonuç tablosu
- `results/results.csv`, `results/*_confusion_matrix.png`, `results/*_classification_report.txt`
- `models/linear_svm.joblib`, `models/rbf_svm.joblib`

Demo arayüzü (önce `main.py` çalıştırılmış olmalı):

```bash
streamlit run app/app.py
```

Tarayıcıda `http://localhost:8501` adresi açılır. Metin kutusuna İngilizce bir haber yapıştırıp "Tahmin et" düğmesine basınca iki modelin tahmini gösterilir. Denemek için örnek bir haber (beklenen tahmin: sport):

```text
Arsenal beat Chelsea 2-1 in a thrilling Premier League match, with the striker scoring twice in the second half.
```

Testler:

```bash
python -m pytest
```

Testler, veri hazırlama, ön işleme, değerlendirme ve model fonksiyonlarının beklendiği gibi çalıştığını ve kodda hata olup olmadığını kontrol etmek amacıyla, yapay zeka desteğiyle hazırlanmıştır. Ayrıca projeyi değerlendirecek kişinin, kurulumdan sonra uzun süren deneyi çalıştırmadan kodun doğru çalıştığını kısa sürede doğrulayabilmesi için eklenmiştir.

Notebook'lar (`02_comparison` için önce `main.py` çalıştırılmış olmalı):

```bash
jupyter notebook notebooks/
```

## Proje Yapısı

```text
linear-vs-rbf-svm-text-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── main.py                  # deneyi çalıştırır
├── app/
│   └── app.py               # streamlit demo
├── data/
│   └── raw/                 # veri seti (5 sınıf klasörü)
├── notebooks/
│   ├── 01_eda.ipynb         # veri analizi
│   └── 02_comparison.ipynb  # linear - rbf karşılaştırması
├── results/                 # main.py ve notebook çıktıları
├── src/
│   ├── data.py              # veri okuma, kopyaları silme, train/test split
│   ├── preprocessing.py     # metin temizleme, tf-idf
│   ├── evaluate.py          # metrikler, confusion matrix
│   ├── svm_experiment.py    # iki kernel için ortak grid search
│   ├── linear_svm.py        # linear svm parametreleri
│   └── rbf_svm.py           # rbf svm parametreleri
└── tests/                   # pytest testleri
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
