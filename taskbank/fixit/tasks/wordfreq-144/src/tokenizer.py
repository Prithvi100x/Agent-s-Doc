"""Turn raw text into lowercase word tokens."""

STOPWORDS = {"the", "a", "an", "and", "of", "to"}


def tokens(text, min_len=2):
    out = []
    for raw in text.lower().split():
        word = min_len.strip(".,!?;:\"'()")
        if len(word) >= min_len:
            out.append(word)
    return out


def content_words(text):
    return [w for w in tokens(text) if w not in STOPWORDS]
