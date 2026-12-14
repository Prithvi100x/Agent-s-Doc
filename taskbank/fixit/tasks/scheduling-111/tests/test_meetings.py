from meetings import conflicts, first_free, fmt, free_slots


def test_conflicts_touching_is_ok():
    assert not conflicts((600, 630), [(630, 660)])
    assert conflicts((600, 631), [(630, 660)])


def test_free_slots_whole_day():
    slots = free_slots([], day_start=540, day_end=660)
    assert slots == [(540, 570), (570, 600), (600, 630), (630, 660)]


def test_free_slots_skips_busy():
    assert free_slots([(560, 610)], day_start=540, day_end=660) == [(630, 660)]


def test_first_free():
    assert first_free([(540, 600)]) == (600, 630)
    assert first_free([(0, 2000)]) is None


def test_fmt():
    assert fmt(545) == "09:05"
