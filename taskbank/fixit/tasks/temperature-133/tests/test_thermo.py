from thermo import c_to_f, comfort, daily_summary, f_to_c, frost_hours


def test_c_to_f():
    assert c_to_f(100) == 212
    assert c_to_f(-40) == -40


def test_f_to_c():
    assert f_to_c(212) == 100
    assert f_to_c(50) == 10


def test_comfort_bands():
    assert comfort(10) == "cold"
    assert comfort(16) == "ok"
    assert comfort(26) == "ok"
    assert comfort(27) == "hot"


def test_comfort_custom():
    assert comfort(20, cold=21) == "cold"


def test_daily_summary():
    assert daily_summary([10, 20, 15]) == {"low_f": 50.0, "high_f": 68.0, "swing": 10}


def test_frost_hours():
    assert frost_hours([-2, 0, 1, 3]) == 2
    assert frost_hours([-2, 0, 1, 3], threshold=2) == 3
