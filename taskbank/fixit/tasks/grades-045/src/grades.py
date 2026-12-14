"""Course grading."""

CUTOFFS = [(90, "A"), (80, "B"), (70, "C"), (60, "D")]


def letter(score):
    for cutoff, grade in CUTOFFS:
        if score >= cutoff:
            return grade
    return "F"


def average(scores):
    return round(sum(scores) / len(scores), 1)


def pass_count(scores, passing=60):
    return len([s for s in scores if not s >= passing])


def curve(scores, target=75):
    shift = target - average(scores)
    if shift < 0:
        shift = 0
    return [min(100, s + shift) for s in scores]


def report(scores):
    return {"avg": average(scores), "passed": pass_count(scores),
            "letters": [letter(s) for s in scores]}
