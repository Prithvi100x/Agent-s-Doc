from shipping import cheapest, quote, weight_surcharge


def test_surcharge():
    assert weight_surcharge(1) == 0
    assert weight_surcharge(4) == 3.0


def test_quote_zone_one():
    assert quote("12345", 1, 10) == 4.0


def test_quote_zone_two_heavy():
    assert quote("55555", 3, 10) == 8.0


def test_quote_zone_three():
    assert quote("90210", 2, 10) == 9.0


def test_free_shipping_threshold():
    assert quote("90210", 9, 50) == 0.0
    assert quote("90210", 2, 49.99) == 9.0


def test_cheapest():
    assert cheapest(["90210", "30000", "60000"], 1, 10) == "30000"
