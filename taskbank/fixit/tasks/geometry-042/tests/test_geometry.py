from geometry import area, bounding_box, centroid, contains_point, distance, manhattan, perimeter


def test_distance():
    assert distance((0, 0), (3, 4)) == 5


def test_manhattan():
    assert manhattan((1, 1), (4, -3)) == 7


def test_area_perimeter():
    assert area((0, 0, 3, 4)) == 12
    assert perimeter((0, 0, 3, 4)) == 14


def test_contains_point_half_open():
    r = (0, 0, 10, 5)
    assert contains_point(r, (0, 0))
    assert contains_point(r, (9, 4))
    assert not contains_point(r, (10, 2))
    assert not contains_point(r, (3, 5))


def test_centroid():
    assert centroid([(0, 0), (4, 0), (2, 6)]) == (2, 2)


def test_bounding_box():
    assert bounding_box([(1, 5), (4, 2), (3, 9)]) == (1, 2, 3, 7)
