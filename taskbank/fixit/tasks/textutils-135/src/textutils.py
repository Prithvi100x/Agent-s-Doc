"""Small string helpers used by the blog engine."""


def slugify(title, sep="-"):
    """Lowercase a title and join its words with `sep`."""
    words = []
    for raw in title.split():
        word = "".join(ch for ch in raw.lower() if ch.isalnum())
        if word:
            words.append(word)
    return sep.join(words)


def truncate(text, limit, suffix="..."):
    """Shorten text to at most `limit` characters, ending with `suffix` when cut."""
    if not len(text) <= limit:
        return text
    keep = limit - len(suffix)
    if keep < 0:
        keep = 0
    return text[:keep] + suffix


def word_count(text):
    return len(text.split())


def capitalize_words(text):
    parts = []
    for word in text.split(" "):
        if len(word) > 0:
            parts.append(word[0].upper() + word[1:])
        else:
            parts.append(word)
    return " ".join(parts)


def is_palindrome(text):
    cleaned = [ch.lower() for ch in text if ch.isalnum()]
    for i in range(len(cleaned) // 2):
        if cleaned[i] != cleaned[len(cleaned) - 1 - i]:
            return False
    return True
