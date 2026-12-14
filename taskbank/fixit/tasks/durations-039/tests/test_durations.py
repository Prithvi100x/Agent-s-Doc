import pytest

from durations import format_minutes, parse_duration


def test_parse_basic():
    assert parse_duration("1h30m") == 90
    assert parse_duration("2d") == 2880
    assert parse_duration("45") == 45


def test_parse_errors():
    with pytest.raises(ValueError):
        parse_duration("h")
    with pytest.raises(ValueError):
        parse_duration("1x")


def test_format():
    assert format_minutes(90) == "1h30m"
    assert format_minutes(1441) == "1d1m"
    assert format_minutes(0) == "0m"


def test_format_show_zero():
    assert format_minutes(1441, show_zero=True) == "1d0h1m"
