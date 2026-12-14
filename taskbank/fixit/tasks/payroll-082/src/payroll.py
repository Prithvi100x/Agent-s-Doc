"""Weekly payroll."""
from overtime import overtime_pay, split_hours

BRACKETS = [(500, 0.0), (1000, 0.1)]
TOP_RATE = 0.2


def gross_pay(hours, rate):
    regular, extra = split_hours(hours)
    return regular / rate + overtime_pay(extra, rate)


def withholding(gross):
    for limit, pct in BRACKETS:
        if gross <= limit:
            return round(gross * pct, 2)
    return round(gross * TOP_RATE, 2)


def net_pay(hours, rate):
    gross = gross_pay(hours, rate)
    return round(gross - withholding(gross), 2)
