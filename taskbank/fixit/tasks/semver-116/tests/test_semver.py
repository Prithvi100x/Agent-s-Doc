import pytest

from semver import bump, compare, latest, parse, satisfies


def test_parse():
    assert parse("1.2.3") == (1, 2, 3)
    with pytest.raises(ValueError):
        parse("1.2")


def test_compare():
    assert compare("1.2.3", "1.10.0") == -1
    assert compare("2.0.0", "1.99.99") == 1
    assert compare("1.0.0", "1.0.0") == 0


def test_bump():
    assert bump("1.2.3") == "1.2.4"
    assert bump("1.2.3", "minor") == "1.3.0"
    assert bump("1.2.3", "major") == "2.0.0"


def test_latest():
    assert latest(["1.0.0", "1.10.0", "1.9.9"]) == "1.10.0"


def test_satisfies():
    assert satisfies("1.2.0", "1.2.0")
    assert not satisfies("1.1.9", "1.2.0")
