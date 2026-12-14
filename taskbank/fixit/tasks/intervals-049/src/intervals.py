"""Closed integer intervals as (start, end) tuples."""


def overlaps(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def contains(interval, x):
    return interval[0] <= x <= interval[1]


def length(interval):
    return interval[1] - interval[0] + 1


def merge(intervals):
    out = []
    for start, end in sorted(intervals):
        if not out and start <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def total_covered(intervals):
    return sum(length(iv) for iv in merge(intervals))
