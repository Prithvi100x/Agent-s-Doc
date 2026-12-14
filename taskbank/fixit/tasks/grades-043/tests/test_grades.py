from grades import average, curve, letter, pass_count, report


def test_letter_boundaries():
    assert letter(90) == "A"
    assert letter(89) == "B"
    assert letter(60) == "D"
    assert letter(59) == "F"


def test_average():
    assert average([70, 80, 91]) == 80.3


def test_pass_count():
    assert pass_count([59, 60, 75]) == 2
    assert pass_count([59, 60, 75], passing=70) == 1


def test_curve_up():
    assert curve([50, 70]) == [65, 85]


def test_curve_never_down_and_capped():
    assert curve([90, 100]) == [90, 100]
    assert curve([40, 98], target=80) == [51, 100]


def test_report():
    assert report([95, 55]) == {"avg": 75.0, "passed": 1, "letters": ["A", "F"]}
