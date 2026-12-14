"""Calendar arithmetic without the datetime module (for an embedded device)."""

DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def is_leap_year(year):
    if year % 400 == 0:
        return True
    if year % 100 == 0:
        return False
    return year % 4 == 0


def days_in_month(year, month):
    if month == 2 and is_leap_year(year):
        return 29
    return DAYS[month - 1]


def day_of_year(year, month, day):
    total = day
    for m in range(1, month):
        total += days_in_month(year, m)
    return total


def quarter(month):
    return (month - 1) // 3 + 1


def weekday_name(index, start=0):
    """Name of the weekday `index` days after weekday `start` (0 = Monday)."""
    return WEEKDAYS[(start + index) % 7]


def add_days(year, month, day, n):
    """Add n >= 0 days to a date and return (year, month, day)."""
    for _ in range(n):
        day += 1
        if day >= days_in_month(year, month):
            day = 1
            month += 1
            if month > 12:
                month = 1
                year += 1
    return year, month, day
