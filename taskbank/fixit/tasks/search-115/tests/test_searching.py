from searching import binary_search, count_in_range, find_all, first_greater


def test_binary_search_hits():
    items = [1, 3, 5, 7, 9, 11]
    assert binary_search(items, 1) == 0
    assert binary_search(items, 11) == 5
    assert binary_search(items, 7) == 3


def test_binary_search_miss():
    assert binary_search([1, 3, 5], 4) == -1
    assert binary_search([], 4) == -1


def test_find_all():
    assert find_all([1, 2, 1, 3, 1], 1) == [0, 2, 4]


def test_first_greater():
    assert first_greater([1, 4, 4, 9], 4) == 3
    assert first_greater([1, 2], 5) == 2


def test_count_in_range_half_open():
    assert count_in_range([1, 2, 3, 4, 5], 2, 4) == 2
