"""Shipping quotes."""
from zones import base_rate, zone_for

FREE_OVER = 50


def weight_surcharge(weight_kg, included=2, per_kg=1.5):
    extra = weight_kg - included
    if extra <= 0:
        return 0
    return extra * per_kg


def quote(postcode, weight_kg, order_total):
    if order_total >= FREE_OVER:
        return 0.0
    zone = zone_for(postcode)
    return round(base_rate(zone) + weight_surcharge(weight_kg), 2)


def cheapest(postcodes, weight_kg, order_total):
    quotes = [(quote(weight_kg, p, order_total), p) for p in postcodes]
    return min(quotes)[1]
