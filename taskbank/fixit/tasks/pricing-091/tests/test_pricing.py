from pricing import bulk_discount, checkout, subtotal


def test_subtotal():
    assert subtotal([(2.5, 4), (1, 3)]) == 13


def test_bulk_discount_threshold():
    assert bulk_discount(99) == 0
    assert bulk_discount(100) == 10
    assert bulk_discount(200, pct=5) == 10


def test_checkout_small_order_ny():
    assert checkout([(10, 2)], "NY") == 20.8


def test_checkout_big_order_ca():
    assert checkout([(50, 3)], "CA") == 144.79


def test_checkout_exempt():
    assert checkout([(10, 2)], "CA", exempt=True) == 20


def test_checkout_unknown_region():
    assert checkout([(10, 1)], "TX") == 10.5
