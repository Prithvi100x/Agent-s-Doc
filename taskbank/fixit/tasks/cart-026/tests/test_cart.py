import pytest

from cart import Cart


def test_add_and_count():
    c = Cart()
    c.add("pen", 1.5, 2)
    assert c.add("ink", 4) == 3


def test_cart_limit():
    c = Cart(max_items=3)
    c.add("pen", 1, 3)
    with pytest.raises(ValueError):
        c.add("pen", 1)


def test_remove_partial_and_all():
    c = Cart()
    c.add("pen", 1, 3)
    c.remove("pen")
    assert c.lines == {"pen": 2}
    c.remove("pen", 2)
    assert c.lines == {}


def test_total_without_coupon():
    c = Cart()
    c.add("pen", 1.5, 2)
    c.add("ink", 4)
    assert c.total() == 7.0


def test_coupon():
    c = Cart()
    c.add("ink", 40)
    assert c.apply_coupon("SAVE25")
    assert c.total() == 30.0


def test_bad_coupon():
    c = Cart()
    assert not c.apply_coupon("FREE")
    assert not c.apply_coupon("SAVEx")
