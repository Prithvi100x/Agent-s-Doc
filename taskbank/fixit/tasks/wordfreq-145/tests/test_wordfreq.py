from wordfreq import frequencies, share, top_n

DOC = "The cat and the hat. A cat, a bat, a cat! Of mice and men; x y"


def test_frequencies_skip_stopwords_and_short_words():
    assert frequencies(DOC) == {"cat": 3, "hat": 1, "bat": 1, "mice": 1, "men": 1}


def test_top_n_default():
    assert top_n(DOC) == [("cat", 3), ("bat", 1), ("hat", 1)]


def test_top_n_one():
    assert top_n(DOC, n=1) == [("cat", 3)]


def test_share():
    assert share(DOC, "cat") == 0.429
    assert share("", "cat") == 0.0
