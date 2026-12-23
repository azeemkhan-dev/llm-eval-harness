"""Statistics for comparing two prompt conditions on the same questions.

Everything here uses the standard library only.

- Accuracy intervals: Wilson and exact Clopper-Pearson. The normal (CLT) interval is
  left out on purpose, because it is too narrow at a few hundred items.
- McNemar's exact test on the paired right/wrong outcomes.
- A paired bootstrap interval for the accuracy difference. It can resample whole
  clusters, such as a question and its rewritten variants, so that items sharing a
  source question are not counted as independent evidence.
- Cohen's kappa for agreement between two graders.
- Exact power and minimum detectable effect for McNemar's test, to check before a run
  whether the sample is big enough to see the difference we care about.

Paired outcomes are always given as (A, B) in the same item order, and a difference
means accuracy(B) - accuracy(A).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

# --- binomial helpers ---------------------------------------------------------------


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    log_comb = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return log_comb + k * math.log(p) + (n - k) * math.log1p(-p)


def binom_pmf(k: int, n: int, p: float) -> float:
    if not 0 <= k <= n:
        return 0.0
    return math.exp(_log_binom_pmf(k, n, p))


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(binom_pmf(i, n, p) for i in range(k + 1)))


def _check_count(k: int, n: int) -> None:
    if n < 1 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n >= 1, got k={k}, n={n}")


def _check_confidence(confidence: float) -> None:
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")


# --- accuracy intervals -------------------------------------------------------------


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    method: str


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> Interval:
    """Wilson score interval for a proportion k/n."""
    _check_count(k, n)
    _check_confidence(confidence)
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return Interval(p, max(0.0, centre - half), min(1.0, centre + half), "wilson")


def _bisect(f: Callable[[float], float], lo: float, hi: float, iterations: int = 100) -> float:
    """Root of a function that is decreasing on [lo, hi]."""
    for _ in range(iterations):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson_interval(k: int, n: int, confidence: float = 0.95) -> Interval:
    """Exact (Clopper-Pearson) interval: covers the true rate at least `confidence` of
    the time, for every true rate."""
    _check_count(k, n)
    _check_confidence(confidence)
    tail = (1 - confidence) / 2
    # The low end is where P(X >= k | p), which rises with p, reaches the tail
    # probability; the high end is where P(X <= k | p), which falls with p, does.
    low = 0.0 if k == 0 else _bisect(lambda p: tail - (1 - binom_cdf(k - 1, n, p)), 0.0, 1.0)
    high = 1.0 if k == n else _bisect(lambda p: binom_cdf(k, n, p) - tail, 0.0, 1.0)
    return Interval(k / n, low, high, "clopper-pearson")


# --- paired comparison --------------------------------------------------------------


@dataclass(frozen=True)
class PairedCounts:
    both: int  # A right, B right
    only_a: int  # A right, B wrong
    only_b: int  # A wrong, B right
    neither: int  # both wrong

    @property
    def n(self) -> int:
        return self.both + self.only_a + self.only_b + self.neither

    @property
    def discordant(self) -> int:
        return self.only_a + self.only_b

    @property
    def difference(self) -> float:
        """accuracy(B) - accuracy(A)."""
        return (self.only_b - self.only_a) / self.n if self.n else 0.0


def _check_paired(a: Sequence[bool], b: Sequence[bool]) -> None:
    if len(a) != len(b):
        raise ValueError(f"paired outcomes differ in length: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("no paired outcomes")


def paired_counts(a: Sequence[bool], b: Sequence[bool]) -> PairedCounts:
    _check_paired(a, b)
    both = only_a = only_b = neither = 0
    for x, y in zip(a, b, strict=True):
        if x and y:
            both += 1
        elif x:
            only_a += 1
        elif y:
            only_b += 1
        else:
            neither += 1
    return PairedCounts(both, only_a, only_b, neither)


@dataclass(frozen=True)
class McNemarResult:
    only_a: int
    only_b: int
    p_value: float


def mcnemar_exact(only_a: int, only_b: int) -> McNemarResult:
    """Two-sided exact McNemar test.

    Only the discordant pairs carry information. Under "no difference" each of them is
    equally likely to favour A or B, so the smaller count is compared with
    Binomial(discordant, 0.5).
    """
    if only_a < 0 or only_b < 0:
        raise ValueError("counts must be non-negative")
    d = only_a + only_b
    if d == 0:
        return McNemarResult(only_a, only_b, 1.0)
    p = min(1.0, 2 * binom_cdf(min(only_a, only_b), d, 0.5))
    return McNemarResult(only_a, only_b, p)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down correction for running several tests at once, in input order.

    An adjusted value below alpha is significant with the chance of even one false alarm
    across the whole family held at alpha.
    """
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("p-values must be between 0 and 1")
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(sorted(range(len(p_values)), key=lambda i: p_values[i])):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


@dataclass(frozen=True)
class BootstrapResult:
    difference: float  # accuracy(B) - accuracy(A) on the actual data
    low: float
    high: float
    confidence: float
    resamples: int
    clusters: int


def paired_bootstrap(
    a: Sequence[bool],
    b: Sequence[bool],
    *,
    clusters: Sequence[Hashable] | None = None,
    resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapResult:
    """Percentile bootstrap interval for accuracy(B) - accuracy(A).

    Items are resampled as pairs, so each resample keeps the A and B outcome of the same
    question together. With `clusters`, whole clusters are resampled instead, which is
    the right unit when several items come from one source question.
    """
    _check_paired(a, b)
    _check_confidence(confidence)
    if resamples < 1:
        raise ValueError("resamples must be >= 1")
    keys: Sequence[Hashable] = clusters if clusters is not None else range(len(a))
    if len(keys) != len(a):
        raise ValueError("clusters must have one entry per item")

    # Each cluster reduces to (sum of B-A differences, item count).
    groups: dict[Hashable, list[int]] = {}
    for key, x, y in zip(keys, a, b, strict=True):
        g = groups.setdefault(key, [0, 0])
        g[0] += int(y) - int(x)
        g[1] += 1
    sums = [g[0] for g in groups.values()]
    sizes = [g[1] for g in groups.values()]
    m = len(sums)

    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(resamples):
        total = size = 0
        for _ in range(m):
            j = rng.randrange(m)
            total += sums[j]
            size += sizes[j]
        diffs.append(total / size)
    diffs.sort()
    tail = (1 - confidence) / 2
    low = diffs[max(0, math.floor(tail * resamples))]
    high = diffs[min(resamples - 1, math.ceil((1 - tail) * resamples) - 1)]
    actual = sum(sums) / sum(sizes)
    return BootstrapResult(actual, low, high, confidence, resamples, m)


# --- agreement ----------------------------------------------------------------------


def cohen_kappa(x: Sequence[Hashable], y: Sequence[Hashable]) -> float:
    """Cohen's kappa for two raters labelling the same items.

    Returns NaN when the expected agreement is already 1 (both raters always give the
    same single label), where kappa is undefined.
    """
    if len(x) != len(y):
        raise ValueError(f"label lists differ in length: {len(x)} vs {len(y)}")
    if not x:
        raise ValueError("no labels")
    n = len(x)
    observed = sum(p == q for p, q in zip(x, y, strict=True)) / n
    labels = set(x) | set(y)
    expected = sum((list(x).count(lab) / n) * (list(y).count(lab) / n) for lab in labels)
    if expected >= 1.0:
        return math.nan
    return (observed - expected) / (1 - expected)


# --- power --------------------------------------------------------------------------


def _mcnemar_reject_below(d: int, alpha: float) -> int:
    """Largest k with 2 * P(X <= k) <= alpha for X ~ Binomial(d, 0.5), or -1 if none."""
    k = -1
    cdf = 0.0
    for i in range(d // 2 + 1):
        cdf += binom_pmf(i, d, 0.5)
        if 2 * cdf <= alpha:
            k = i
        else:
            break
    return k


def mcnemar_power(n: int, p_only_a: float, p_only_b: float, alpha: float = 0.05) -> float:
    """Exact power of the two-sided McNemar test at level `alpha`.

    `p_only_a` and `p_only_b` are the chances that a question is answered right by only
    A or only B. The number of discordant pairs is Binomial(n, p_only_a + p_only_b), and
    each discordant pair favours B with probability p_only_b / (p_only_a + p_only_b).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    r = p_only_a + p_only_b
    if p_only_a < 0 or p_only_b < 0 or r > 1:
        raise ValueError("need non-negative probabilities that sum to at most 1")
    if r == 0:
        return 0.0
    q = p_only_b / r
    power = 0.0
    for d in range(1, n + 1):
        weight = binom_pmf(d, n, r)
        if weight < 1e-15:
            continue
        k = _mcnemar_reject_below(d, alpha)
        if k < 0:
            continue
        # Reject when the B-favouring count is <= k or >= d - k.
        reject = binom_cdf(k, d, q) + (1 - binom_cdf(d - k - 1, d, q))
        power += weight * min(1.0, reject)
    return power


def minimum_detectable_effect(
    n: int, discordant_rate: float, alpha: float = 0.05, power: float = 0.8
) -> float | None:
    """Smallest accuracy difference the McNemar test finds with the given power.

    The discordant rate (the share of questions the two conditions disagree on) is an
    assumption; a short pilot run is the usual way to estimate it. Returns None when
    even the largest difference possible at that rate does not reach the target power.
    """
    if not 0 < discordant_rate <= 1:
        raise ValueError("discordant_rate must be in (0, 1]")
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1)")

    def power_at(delta: float) -> float:
        return mcnemar_power(n, (discordant_rate - delta) / 2, (discordant_rate + delta) / 2, alpha)

    if power_at(discordant_rate) < power:
        return None
    lo, hi = 0.0, discordant_rate
    for _ in range(30):
        mid = (lo + hi) / 2
        if power_at(mid) >= power:
            hi = mid
        else:
            lo = mid
    return hi
