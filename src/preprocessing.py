import re

from sklearn.feature_extraction.text import TfidfVectorizer


def clean_text(text):
    # küçük harf, harf dışındaki her şeyi sil
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_tfidf():
    # linear ve rbf deneylerinde aynı ayarlar kullanılıyor
    return TfidfVectorizer(
        preprocessor=clean_text,
        stop_words="english",
        ngram_range=(1, 1),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
