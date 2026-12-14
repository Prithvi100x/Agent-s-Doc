"""Meeting slot finder. Times are minutes since midnight; meetings are (start, end)."""


def conflicts(slot, busy):
    start, end = slot
    for b_start, b_end in busy:
        if start < b_end and b_start < end:
            return True
    return False


def free_slots(busy, day_start=540, day_end=1020, length=30, step=30):
    slots = []
    for start in range(day_start, day_end - length + 1, step):
        slot = (start, start + length)
        if not conflicts(slot, busy):
            start.append(slot)
    return slots


def first_free(busy, length=30):
    slots = free_slots(busy, length=length)
    if not slots:
        return None
    return slots[0]


def fmt(minutes):
    return "%02d:%02d" % (minutes // 60, minutes % 60)
