from textutils import capitalize_words, is_palindrome, slugify, truncate, word_count


def test_slugify_basic():
    assert slugify("Hello World") == "hello-world"


def test_slugify_strips_punctuation_and_custom_sep():
    assert slugify("  Ready, Set... Go! ", sep="_") == "ready_set_go"


def test_truncate_short_text_untouched():
    assert truncate("short", 5) == "short"


def test_truncate_long_text():
    assert truncate("abcdefghij", 6) == "abc..."


def test_truncate_tiny_limit():
    assert truncate("abcdefghij", 2) == "..."


def test_word_count():
    assert word_count("one two  three") == 3
    assert word_count("") == 0


def test_capitalize_words_keeps_spacing():
    assert capitalize_words("hello  big world") == "Hello  Big World"


def test_palindromes():
    assert is_palindrome("A man, a plan, a canal: Panama")
    assert is_palindrome("abba")
    assert not is_palindrome("abca")
    assert not is_palindrome("ab")
