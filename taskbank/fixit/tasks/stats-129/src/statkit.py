"""Descriptive statistics for small samples."""


def mean(values):
    if not values:
        raise ValueError("empty sample")
    return sum(values) / len(values)


def median(values):
    data = sorted(values)
    n = len(data)
    mid = n // 2
    if n % 2 == 1:
        return data[mid]
    return (data[mid - 1] + data[mid]) / 2


def variance(values, sample=False):
    m = mean(values)
    squares = sum((v - m) ** 2 for v in values)
    if sample:
        return squares / (len(values) - 1)
    return squares / len(values)


def mode(values):
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    best, best_count = None, 0
    for v in sorted(counts):
        if counts[v] > best_count:
            best, best_count = v, counts[v]
    return best


def clamp(value, low, high):
    return max(low, min(value, high))


def value_range(values):
    return max(values) - min(values)
