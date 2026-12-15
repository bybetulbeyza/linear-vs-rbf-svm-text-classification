from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset(data_dir="data/raw"):
    # klasör adı = sınıf
    # sorted koymazsak sıra her seferinde değişebiliyor
    rows = []
    for path in sorted(Path(data_dir).glob("*/*.txt")):
        text = path.read_text(encoding="utf-8")
        rows.append({"text": text, "label": path.parent.name})
    return pd.DataFrame(rows, columns=["text", "label"])


def remove_duplicates(df):
    # 98 tane birebir aynı haber var, split'ten önce atmazsak test'e sızıyor
    return df.drop_duplicates(subset="text").reset_index(drop=True)


def split_data(df, test_size=0.2, random_state=42):
    # stratify -> train/test'te sınıf oranları aynı kalsın
    # random_state=42 sabit, rbf tarafıyla aynı split olsun
    return train_test_split(
        df["text"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )
