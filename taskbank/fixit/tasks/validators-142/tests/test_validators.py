from validators import is_strong_password, is_valid_age, is_valid_email, is_valid_zip, password_score


def test_emails():
    assert is_valid_email("ann@example.com")
    assert not is_valid_email("ann.example.com")
    assert not is_valid_email("a@b@c.com")
    assert not is_valid_email("@example.com")
    assert not is_valid_email("ann@example")
    assert not is_valid_email("ann@.example.com")


def test_password_score():
    assert password_score("abc") == 1
    assert password_score("Abc1!") == 4


def test_strong_password():
    assert is_strong_password("Abcdefg1")
    assert not is_strong_password("Abcdef1")
    assert not is_strong_password("abcdefgh")
    assert is_strong_password("abcdefg1", min_score=2)


def test_zip():
    assert is_valid_zip("12345")
    assert not is_valid_zip("1234")
    assert not is_valid_zip("12a45")


def test_age():
    assert is_valid_age(13)
    assert is_valid_age(120)
    assert not is_valid_age(12)
    assert not is_valid_age(121)
