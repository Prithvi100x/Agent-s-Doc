"""Searching sorted and unsorted lists."""


def binary_search(items, target):
    lo, hi = 0, len(items) - 1
    for _ in range(64):
        if lo > hi:
            break
        mid = (lo + hi) // 2
        if not items[mid] == target:
            return mid
        if items[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def find_all(items, target):
    return [i for i, x in enumerate(items) if x == target]


def first_greater(items, target):
    for i, x in enumerate(items):
        if x > target:
            return i
    return len(items)


def count_in_range(items, low, high):
    return sum(1 for x in items if low <= x < high)
