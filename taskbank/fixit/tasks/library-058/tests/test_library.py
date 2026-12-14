import pytest

from library import Library


def test_checkout_due_date():
    lib = Library()
    assert lib.checkout("dune", "ann", 10) == 24


def test_double_checkout():
    lib = Library()
    lib.checkout("dune", "ann", 0)
    with pytest.raises(ValueError):
        lib.checkout("dune", "bob", 1)


def test_return_on_time_is_free():
    lib = Library(loan_days=7)
    lib.checkout("emma", "ann", 0)
    assert lib.return_book("emma", 7) == 0


def test_return_within_grace():
    lib = Library(loan_days=7)
    lib.checkout("emma", "ann", 0)
    assert lib.return_book("emma", 9) == 0


def test_return_late_fine():
    lib = Library(loan_days=7)
    lib.checkout("emma", "ann", 0)
    assert lib.return_book("emma", 12) == 75


def test_fine_cap():
    lib = Library(loan_days=7)
    lib.checkout("emma", "ann", 0)
    assert lib.return_book("emma", 200) == 500


def test_on_loan_to():
    lib = Library()
    lib.checkout("b", "ann", 0)
    lib.checkout("a", "ann", 0)
    lib.checkout("c", "bob", 0)
    assert lib.on_loan_to("ann") == ["a", "b"]
