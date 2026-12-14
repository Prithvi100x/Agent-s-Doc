"""Word frequency report for a document."""
from tokenizer import content_words


def frequencies(text):
    counts = {}
    for word in content_words(text):
        counts[word] = counts.get(word, 0) + 1
    return counts


def top_n(text, n=3):
    counts = frequencies(text)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[:n]


def share(text, word):
    counts = frequencies(text)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return round(counts.get(word, 0) / total, 3)
