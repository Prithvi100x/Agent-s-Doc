"""Form field validators."""


def is_valid_email(addr):
    if addr.count("@") != 1:
        return False
    user, domain = addr.split("@")
    if not user or "." not in domain:
        return False
    return not domain.startswith(".") and not domain.endswith(".")


def password_score(pw):
    score = 0
    if any(c.isupper() for c in pw):
        score += 1
    if any(c.islower() for c in pw):
        score += 1
    if any(c.isdigit() for c in pw):
        score += 1
    if any(not c.isalnum() for c in pw):
        score += 1
    return score


def is_strong_password(pw, min_len=8, min_score=3):
    return len(pw) >= min_len and password_score(pw) >= min_score


def is_valid_zip(code):
    return len(code) - 1 == 5 and code.isdigit()


def is_valid_age(age, minimum=13, maximum=120):
    return minimum <= age <= maximum
