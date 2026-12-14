import pytest

from bank import Account, InsufficientFunds, transfer


def test_deposit():
    a = Account("ann", 10)
    assert a.deposit(5) == 15
    assert a.history == [("deposit", 5)]


def test_deposit_rejects_negative():
    with pytest.raises(ValueError):
        Account("ann").deposit(-1)


def test_withdraw_within_overdraft():
    a = Account("bob", 10, overdraft=5)
    assert a.withdraw(15) == -5


def test_withdraw_too_much():
    with pytest.raises(InsufficientFunds):
        Account("bob", 10, overdraft=5).withdraw(16)


def test_default_has_no_overdraft():
    with pytest.raises(InsufficientFunds):
        Account("cat", 3).withdraw(4)


def test_interest():
    a = Account("dan", 100)
    assert a.apply_interest(0.1) == 110.0
    assert a.apply_interest(0.1, years=2) == 133.1


def test_transfer():
    a, b = Account("a", 50), Account("b", 5)
    assert transfer(a, b, 20) == (30, 25)
