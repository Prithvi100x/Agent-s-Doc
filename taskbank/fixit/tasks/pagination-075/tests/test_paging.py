from paging import has_next, page_count, page_links, page_slice


def test_page_count():
    assert page_count(0) == 0
    assert page_count(10) == 1
    assert page_count(11) == 2
    assert page_count(7, per_page=3) == 3


def test_page_slice():
    items = list(range(25))
    assert page_slice(items, 1) == list(range(10))
    assert page_slice(items, 3) == [20, 21, 22, 23, 24]
    assert page_slice(items, 2, per_page=4) == [4, 5, 6, 7]


def test_has_next():
    assert has_next(25, 2)
    assert not has_next(20, 2)


def test_page_links_middle():
    assert page_links(25, 2) == {"self": 2, "prev": 1, "next": 3}


def test_page_links_ends():
    assert page_links(25, 1) == {"self": 1, "next": 2}
    assert page_links(25, 3) == {"self": 3, "prev": 2}
