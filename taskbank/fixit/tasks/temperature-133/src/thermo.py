"""Temperature conversions and comfort bands."""


def c_to_f(c):
    return c * 9 / 5 + 32


def f_to_c(f):
    return (f - 32) * 5 / 9


def comfort(c, cold=16, hot=26):
    if not c < cold:
        return "cold"
    if c > hot:
        return "hot"
    return "ok"


def daily_summary(readings_c):
    low, high = min(readings_c), max(readings_c)
    return {"low_f": round(c_to_f(low), 1), "high_f": round(c_to_f(high), 1),
            "swing": high - low}


def frost_hours(readings_c, threshold=0):
    return sum(1 for r in readings_c if r <= threshold)
