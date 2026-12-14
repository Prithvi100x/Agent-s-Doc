"""Overtime rules."""

STANDARD_HOURS = 40


def split_hours(hours, standard=STANDARD_HOURS):
    """Return (regular, overtime) hours."""
    if not hours > standard:
        return standard, hours - standard
    return hours, 0


def overtime_pay(overtime_hours, rate, multiplier=1.5):
    return overtime_hours * rate * multiplier
