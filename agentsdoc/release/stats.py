"""Statistics for canary decisions. Dependency-free (math only).

All tests are one-sided in the direction "the canary is worse", because the controller
only acts on evidence of harm (rollback) and otherwise waits for more data:

* failure rate, two independent groups (live canary vs live baseline):
  one-sided two-proportion z-test (pooled), or Fisher's exact test when any expected
  cell count is below 5 (small canaries, which is the usual case at 5%).
* failure rate, paired (shadow replay: the same task and seed on both versions):
  exact one-sided McNemar test on the discordant pairs.
* means (cost, latency, judge score): one-sided Welch t-test, with the t distribution
  computed from the regularised incomplete beta function.

p-values are for single looks. The controller looks again at every tick (sequential
testing), which inflates false alarms; it compensates with a minimum effect size and
minimum sample sizes, and a false rollback is cheap (the baseline keeps serving).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from agentsdoc.evals.stats import wilson  # noqa: F401  (re-exported for callers)


def norm_sf(z: float) -> float:
    """P(Z > z) for a standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def two_proportion_z(k1: int, n1: int, k2: int, n2: int) -> float:
    """One-sided p-value for H1: p1 > p2 (pooled two-proportion z-test)."""
    if n1 <= 0 or n2 <= 0:
        return 1.0
    p1, p2 = k1 / n1, k2 / n2
    pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    return norm_sf((p1 - p2) / se)


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_greater(k1: int, n1: int, k2: int, n2: int) -> float:
    """One-sided Fisher exact p-value for H1: p1 > p2.

    Under H0 (and conditioning on the total number of failures K), the failures in group 1
    follow a hypergeometric distribution; p = P(X >= k1).
    """
    if n1 <= 0 or n2 <= 0:
        return 1.0
    big_k, big_n = k1 + k2, n1 + n2
    lo, hi = max(0, big_k - n2), min(big_k, n1)
    denom = _log_comb(big_n, n1)
    p = 0.0
    for x in range(max(k1, lo), hi + 1):
        p += math.exp(_log_comb(big_k, x) + _log_comb(big_n - big_k, n1 - x) - denom)
    return min(1.0, p)


def failure_rate_test(k_canary: int, n_canary: int, k_base: int, n_base: int) -> tuple[str, float]:
    """(test name, one-sided p) for "canary fails more often than baseline"."""
    if n_canary <= 0 or n_base <= 0:
        return "none", 1.0
    pool = (k_canary + k_base) / (n_canary + n_base)
    expected = [n_canary * pool, n_canary * (1 - pool), n_base * pool, n_base * (1 - pool)]
    if min(expected) < 5:
        return "fisher", fisher_greater(k_canary, n_canary, k_base, n_base)
    return "z", two_proportion_z(k_canary, n_canary, k_base, n_base)


def binom_sf(k: int, n: int, p: float = 0.5) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return min(1.0, sum(math.exp(_log_comb(n, i) + i * math.log(p) + (n - i) * math.log(1 - p))
                        for i in range(k, n + 1)))


def mcnemar_greater(worse: int, better: int) -> float:
    """Exact one-sided McNemar p for "canary worse": worse = pairs where only the canary
    failed, better = pairs where only the baseline failed."""
    n = worse + better
    if n == 0:
        return 1.0
    return binom_sf(worse, n, 0.5)


# ---- t distribution ----------------------------------------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes, Lentz)."""
    tiny, eps = 1e-300, 3e-14
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def t_sf(t: float, df: float) -> float:
    """P(T > t) for Student's t with df degrees of freedom."""
    if df <= 0 or math.isnan(t):
        return 0.5
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2.0, 0.5, x)
    return tail if t > 0 else 1.0 - tail


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def variance(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def welch_greater(a: Sequence[float], b: Sequence[float]) -> float:
    """One-sided Welch t-test p-value for H1: mean(a) > mean(b)."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 1.0
    diff = mean(a) - mean(b)
    va, vb = variance(a) / na, variance(b) / nb
    se2 = va + vb
    if se2 <= 0:
        return 0.0 if diff > 0 else 1.0
    df = se2 * se2 / ((va * va) / (na - 1) + (vb * vb) / (nb - 1)) if (va > 0 or vb > 0) else na + nb - 2
    return t_sf(diff / math.sqrt(se2), df)


def paired_greater(diffs: Sequence[float]) -> float:
    """One-sided paired t-test p-value for H1: mean(diffs) > 0."""
    n = len(diffs)
    if n < 2:
        return 1.0
    m, v = mean(diffs), variance(diffs)
    if v <= 0:
        return 0.0 if m > 0 else 1.0
    return t_sf(m / math.sqrt(v / n), n - 1)
