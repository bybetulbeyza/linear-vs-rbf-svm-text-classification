from src.preprocessing import build_tfidf, clean_text


def test_lowercase():
    assert clean_text("Time Warner PROFIT") == "time warner profit"


def test_removes_digits_and_punctuation():
    assert clean_text("profits jumped 76% to $1.13bn!") == "profits jumped to bn"


def test_extra_spaces():
    assert clean_text("  sales \n\n  boost  ") == "sales boost"


def test_tfidf_drops_stop_words():
    docs = [
        "the market fell and shares dropped",
        "the team won the match and the cup",
        "the market rose as shares climbed",
        "the team lost the match",
    ]
    tfidf = build_tfidf()
    X = tfidf.fit_transform(docs)
    words = set(tfidf.get_feature_names_out())
    assert X.shape[0] == 4
    assert "the" not in words
    # min_df=2: tek belgede geçen kelime alınmıyor
    assert "cup" not in words
    assert {"market", "shares", "team", "match"} <= words
