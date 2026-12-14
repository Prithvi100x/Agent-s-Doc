"""Shipping zones by postal-code prefix."""

ZONE_RATES = {1: 4.0, 2: 6.5, 3: 9.0}


def zone_for(postcode):
    first = int(postcode[0])
    if first <= 3:
        return 1
    if first <= 6:
        return 2
    return 4


def base_rate(zone):
    return ZONE_RATES[zone]
