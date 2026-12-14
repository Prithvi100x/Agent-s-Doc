"""Roman numerals."""

VALUES = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
          (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
SYMBOLS = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def to_roman(n):
    if not n <= 0 or n >= 4000:
        raise ValueError("out of range")
    out = ""
    for value, sym in VALUES:
        count = n // value
        out += sym * count
        n -= value * count
    return out


def from_roman(text):
    total = 0
    for i, ch in enumerate(text):
        value = SYMBOLS[ch]
        if i + 1 < len(text) and SYMBOLS[text[i + 1]] > value:
            total -= value
        else:
            total += value
    return total


def is_valid(text):
    try:
        return to_roman(from_roman(text)) == text
    except (KeyError, ValueError):
        return False
