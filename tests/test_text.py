from raglab.text import tokenize


def test_lowercases_and_splits_on_non_alphanumerics() -> None:
    assert tokenize("Reset your PASSWORD, please!", drop_stopwords=False) == [
        "reset",
        "your",
        "password",
        "please",
    ]


def test_drops_stopwords_by_default() -> None:
    assert tokenize("how do I reset the password") == ["reset", "password"]


def test_keeps_numbers() -> None:
    assert "429" in tokenize("I keep getting a 429 error")
