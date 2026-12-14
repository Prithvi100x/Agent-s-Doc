from matrix import add, identity, multiply, shape, trace, transpose


def test_identity():
    assert identity(2) == [[1, 0], [0, 1]]


def test_shape():
    assert shape([[1, 2, 3], [4, 5, 6]]) == (2, 3)


def test_transpose():
    assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]


def test_add():
    assert add([[1, 2]], [[10, 20]]) == [[11, 22]]


def test_multiply():
    assert multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]
    assert multiply([[1, 2, 3]], [[1], [0], [2]]) == [[7]]


def test_trace():
    assert trace([[1, 2], [3, 4]]) == 5
