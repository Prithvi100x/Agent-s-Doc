import pytest

from inventory import Inventory, OutOfStock


def make():
    inv = Inventory()
    inv.add("apple", 10, 2)
    inv.add("pear", 3, 5)
    return inv


def test_add_accumulates():
    inv = make()
    inv.add("apple", 5, 2)
    assert inv.items["apple"] == 15


def test_add_rejects_zero():
    with pytest.raises(ValueError):
        make().add("kiwi", 0, 1)


def test_remove_returns_remaining():
    assert make().remove("apple", 4) == 6


def test_remove_everything_is_allowed():
    assert make().remove("pear", 3) == 0


def test_remove_too_much():
    with pytest.raises(OutOfStock):
        make().remove("pear", 4)


def test_low_stock_default_threshold():
    inv = make()
    inv.add("plum", 5, 1)
    assert inv.low_stock() == ["pear"]
    assert inv.low_stock(threshold=11) == ["apple", "pear", "plum"]


def test_total_value():
    assert make().total_value() == 35


def test_restock_plan():
    assert make().restock_plan(10) == {"pear": 7}
