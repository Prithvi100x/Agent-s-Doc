from datemath import add_days, day_of_year, days_in_month, is_leap_year, quarter, weekday_name


def test_leap_years():
    assert is_leap_year(2024)
    assert not is_leap_year(2023)
    assert not is_leap_year(1900)
    assert is_leap_year(2000)


def test_days_in_month():
    assert days_in_month(2023, 2) == 28
    assert days_in_month(2024, 2) == 29
    assert days_in_month(2024, 12) == 31
    assert days_in_month(2024, 4) == 30


def test_day_of_year():
    assert day_of_year(2023, 1, 1) == 1
    assert day_of_year(2023, 3, 1) == 60
    assert day_of_year(2024, 3, 1) == 61


def test_quarter():
    assert [quarter(m) for m in (1, 3, 4, 6, 7, 12)] == [1, 1, 2, 2, 3, 4]


def test_weekday_name():
    assert weekday_name(0) == "Mon"
    assert weekday_name(8) == "Tue"
    assert weekday_name(1, start=6) == "Mon"


def test_add_days_rollover():
    assert add_days(2023, 12, 30, 3) == (2024, 1, 2)
    assert add_days(2024, 2, 28, 1) == (2024, 2, 29)
    assert add_days(2023, 2, 28, 1) == (2023, 3, 1)
    assert add_days(2023, 5, 5, 0) == (2023, 5, 5)
