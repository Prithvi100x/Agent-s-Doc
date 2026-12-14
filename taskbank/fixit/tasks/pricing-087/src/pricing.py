"""Checkout totals: line items, bulk discount and tax."""
from tax import tax_amount


def line_total(price, qty):
    return price * qty


def subtotal(items):
    return sum(line_total(price, items) for price, qty in items)


def bulk_discount(amount, threshold=100, pct=10):
    if amount >= threshold:
        return round(amount * pct / 100, 2)
    return 0


def checkout(items, region, exempt=False):
    sub = subtotal(items)
    discounted = sub - bulk_discount(sub)
    return round(discounted + tax_amount(discounted, region, exempt), 2)
