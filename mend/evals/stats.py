"""Small, dependency-free statistics for evals and judge calibration."""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default).

    Better than the normal approximation for small n and for rates near 0 or 1,
    which is exactly where eval pass rates live. Returns (low, high) in [0, 1].
    Note: repeats of the same case are not independent trials, so for suites with
    few cases the interval is optimistic; it is still a much better summary than a
    single number.
    """
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def confusion(pairs: Sequence[tuple[bool, bool]]) -> dict[str, int]:
    """pairs = [(judge_pass, human_pass)] -> counts tp/fp/fn/tn (human is the truth)."""
    out = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for j, h in pairs:
        if j and h:
            out["tp"] += 1
        elif j and not h:
            out["fp"] += 1
        elif not j and h:
            out["fn"] += 1
        else:
            out["tn"] += 1
    return out


def agreement(pairs: Sequence[tuple[bool, bool]]) -> float:
    if not pairs:
        return 0.0
    return sum(1 for j, h in pairs if bool(j) == bool(h)) / len(pairs)


def cohen_kappa(pairs: Sequence[tuple[bool, bool]]) -> float:
    """Cohen's kappa for two binary raters. 1 = perfect, 0 = chance level.

    When both raters always give the same single label, kappa is undefined
    (expected agreement is 1); we return 1.0 if they agree on everything, else 0.0.
    """
    n = len(pairs)
    if n == 0:
        return 0.0
    po = agreement(pairs)
    pj = sum(1 for j, _ in pairs if j) / n
    ph = sum(1 for _, h in pairs if h) / n
    pe = pj * ph + (1 - pj) * (1 - ph)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)
