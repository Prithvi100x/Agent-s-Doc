from payroll import gross_pay, net_pay, withholding


def test_gross_regular():
    assert gross_pay(30, 10) == 300


def test_gross_with_overtime():
    assert gross_pay(45, 20) == 950


def test_gross_exactly_forty():
    assert gross_pay(40, 10) == 400


def test_withholding_brackets():
    assert withholding(500) == 0
    assert withholding(800) == 80
    assert withholding(2000) == 400


def test_net_pay():
    assert net_pay(45, 20) == 855
    assert net_pay(50, 30) == 1320
