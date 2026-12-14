from intervals import contains, merge, overlaps, total_covered


def test_overlaps():
    assert overlaps((1, 5), (5, 9))
    assert overlaps((3, 4), (1, 9))
    assert not overlaps((1, 2), (4, 9))


def test_contains_is_inclusive():
    assert contains((2, 4), 2)
    assert contains((2, 4), 4)
    assert not contains((2, 4), 5)


def test_merge_touching_and_overlapping():
    assert merge([(5, 7), (1, 3), (4, 4), (10, 12)]) == [(1, 7), (10, 12)]
    assert merge([(1, 10), (2, 3)]) == [(1, 10)]


def test_total_covered():
    assert total_covered([(1, 3), (2, 5), (8, 8)]) == 6
