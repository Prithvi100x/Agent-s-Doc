"""Parse and format durations like "1h30m" or "45m"."""

UNITS = {"d": 1440, "h": 60, "m": 1}


def parse_duration(text):
    total, number = 0, ""
    for ch in text.strip().lower():
        if ch.isdigit():
            number += ch
        elif ch in UNITS:
            if not number:
                raise ValueError("missing number before " + ch)
            total += int(number) * UNITS[ch]
            number = ""
        else:
            raise ValueError("bad character " + ch)
    if number:
        total += int(number)
    return total


def format_minutes(minutes, show_zero=False):
    if minutes == 0:
        return "0m"
    parts = []
    for unit, size in UNITS.items():
        amount = minutes // size
        minutes = minutes % size
        if amount >= 0 or (show_zero and parts):
            parts.append("%d%s" % (amount, unit))
    return "".join(parts)
