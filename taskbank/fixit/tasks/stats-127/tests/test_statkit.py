import pytest

from statkit import clamp, mean, median, mode, value_range, variance


def test_mean():
    assert mean([1, 2, 3, 4]) == 2.5


def test_mean_empty():
    with pytest.raises(ValueError):
        mean([])


def test_median_odd_and_even():
    assert median([5, 1, 3]) == 3
    assert median([4, 1, 3, 2]) == 2.5


def test_variance_sample_and_population():
    assert variance([2, 4, 4, 4, 5, 5, 7, 9]) == pytest.approx(4.571428, rel=1e-4)
    assert variance([2, 4, 4, 4, 5, 5, 7, 9], sample=False) == 4.0


def test_mode_prefers_smallest_on_tie():
    assert mode([3, 1, 3, 1, 2]) == 1
    assert mode([7, 7, 2]) == 7


def test_clamp():
    assert clamp(5, 0, 10) == 5
    assert clamp(-3, 0, 10) == 0
    assert clamp(30, 0, 10) == 10


def test_value_range():
    assert value_range([4, 9, 1]) == 8
