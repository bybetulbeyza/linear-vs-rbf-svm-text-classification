from src.data import load_dataset, remove_duplicates, split_data

CLASSES = {"business", "entertainment", "politics", "sport", "tech"}


def test_five_classes():
    df = load_dataset()
    assert set(df["label"]) == CLASSES


def test_no_duplicates_left():
    df = remove_duplicates(load_dataset())
    assert df["text"].duplicated().sum() == 0
    # 2225 dosya, 98 kopya
    assert len(df) == 2225 - 98


def test_split_keeps_class_ratios():
    df = remove_duplicates(load_dataset())
    X_train, X_test, y_train, y_test = split_data(df)
    full = df["label"].value_counts(normalize=True)
    train = y_train.value_counts(normalize=True)
    test = y_test.value_counts(normalize=True)
    assert len(X_train) + len(X_test) == len(df)
    # oranlar tam tutmuyor, %1 fark sorun değil
    assert (train - full).abs().max() < 0.01
    assert (test - full).abs().max() < 0.01
