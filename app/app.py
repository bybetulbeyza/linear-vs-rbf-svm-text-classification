import sys
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
# kaydedilen pipeline src.preprocessing.clean_text'i kullanıyor, import edilebilmesi lazım
sys.path.append(str(ROOT))

MODEL_FILES = {
    "Linear SVM": ROOT / "models" / "linear_svm.joblib",
    "RBF SVM": ROOT / "models" / "rbf_svm.joblib",
}


@st.cache_resource
def load_models():
    return {name: joblib.load(path) for name, path in MODEL_FILES.items()}


st.title("BBC Haber Sınıflandırma")
st.write("Girilen haber metninin kategorisini Linear ve RBF SVM ile tahmin eder.")

if not all(path.exists() for path in MODEL_FILES.values()):
    st.warning("Model dosyaları bulunamadı. Önce proje klasöründe `python main.py` çalıştırın.")
    st.stop()

models = load_models()
text = st.text_area("Haber metni (İngilizce)", height=220)

if st.button("Tahmin et"):
    if not text.strip():
        st.info("Lütfen bir metin girin.")
    else:
        for col, (name, model) in zip(st.columns(len(models)), models.items()):
            col.metric(name, model.predict([text])[0])
