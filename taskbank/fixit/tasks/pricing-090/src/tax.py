"""Sales tax rules."""

RATES = {"CA": 0.0725, "NY": 0.04, "OR": 0.0}


def rate_for(region, exempt=False):
    if exempt:
        return 0.0
    return RATES.get(region, 0.05)


def tax_amount(subtotal, region, exempt=False):
    return round(subtotal * rate_for(region, exempt), 2)
