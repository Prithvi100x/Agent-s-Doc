"""Overdue fine policy."""

GRACE_DAYS = 2


def billable_days(days_late, grace=GRACE_DAYS):
    if days_late <= grace:
        return 0
    return days_late - grace


def fine(days_late, per_day=25, cap=500):
    """Fine in cents."""
    return max(cap, billable_days(days_late) * per_day)
