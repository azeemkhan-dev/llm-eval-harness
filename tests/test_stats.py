from __future__ import annotations

import math

import pytest

from evalharness.cli import main
from evalharness.stats import (
    binom_cdf,
    clopper_pearson_interval,
    cohen_kappa,
    holm_adjust,
    mcnemar_exact,
    mcnemar_power,
    minimum_detectable_effect,
    paired_bootstrap,
    paired_counts,
    wilson_interval,
)

# --- binomial -----------------------------------------------------------------------


def test_binom_cdf_small_cases() -> None:
    assert binom_cdf(0, 3, 0.5) == pytest.approx(1 / 8)
    assert binom_cdf(1, 10, 0.5) == pytest.approx(11 / 1024)
    assert binom_cdf(10, 10, 0.3) == 1.0
    assert binom_cdf(-1, 10, 0.3) == 0.0


def test_binom_cdf_handles_large_n_without_overflow() -> None:
    # math.comb(2000, 1000) is far beyond float range; the log-space pmf is not.
    assert binom_cdf(1000, 2000, 0.5) == pytest.approx(0.5 + 0.5 * 0.01784, abs=1e-4)


# --- intervals ----------------------------------------------------------------------


def test_wilson_matches_reference_value() -> None:
    # 8 of 10, 95%: (0.4902, 0.9433) in the standard tables.
    ci = wilson_interval(8, 10)
    assert ci.estimate == 0.8
    assert ci.low == pytest.approx(0.4902, abs=1e-4)
    assert ci.high == pytest.approx(0.9433, abs=1e-4)


def test_clopper_pearson_matches_reference_value() -> None:
    # 8 of 10, 95%: (0.4439, 0.9748).
    ci = clopper_pearson_interval(8, 10)
    assert ci.low == pytest.approx(0.4439, abs=1e-4)
    assert ci.high == pytest.approx(0.9748, abs=1e-4)


def test_clopper_pearson_edges_have_closed_forms() -> None:
    zero = clopper_pearson_interval(0, 10)
    assert zero.low == 0.0
    assert zero.high == pytest.approx(1 - 0.025 ** (1 / 10), abs=1e-9)
    full = clopper_pearson_interval(10, 10)
    assert full.high == 1.0
    assert full.low == pytest.approx(0.025 ** (1 / 10), abs=1e-9)


def test_exact_interval_coverage_never_drops_below_nominal() -> None:
    # Coverage at a true rate p: the chance that the interval from a Binomial(n, p)
    # draw contains p. Clopper-Pearson guarantees at least 95% for every p.
    n = 30
    intervals = [clopper_pearson_interval(k, n) for k in range(n + 1)]
    for p in (0.02, 0.1, 0.33, 0.5, 0.8, 0.97):
        coverage = sum(
            binom_cdf(k, n, p) - binom_cdf(k - 1, n, p)
            for k, ci in enumerate(intervals)
            if ci.low <= p <= ci.high
        )
        assert coverage >= 0.95 - 1e-9


@pytest.mark.parametrize(("k", "n"), [(-1, 10), (11, 10), (0, 0)])
def test_intervals_reject_bad_counts(k: int, n: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(k, n)


# --- paired counts and McNemar ------------------------------------------------------


def test_paired_counts() -> None:
    a = [True, True, False, False, True]
    b = [True, False, True, False, True]
    counts = paired_counts(a, b)
    assert (counts.both, counts.only_a, counts.only_b, counts.neither) == (2, 1, 1, 1)
    assert counts.n == 5 and counts.discordant == 2 and counts.difference == 0.0


def test_paired_counts_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        paired_counts([True], [True, False])


def test_holm_adjust() -> None:
    # Sorted: 0.01*4, 0.02*3, 0.03*2, 0.04*1, and no value may be below the one before it.
    assert holm_adjust([0.04, 0.01, 0.03, 0.02]) == pytest.approx([0.06, 0.04, 0.06, 0.06])
    assert holm_adjust([0.03]) == [0.03]
    assert holm_adjust([0.9, 0.8]) == [1.0, 1.0]
    assert holm_adjust([]) == []
    with pytest.raises(ValueError):
        holm_adjust([1.5])


def test_mcnemar_reference_values() -> None:
    assert mcnemar_exact(0, 5).p_value == pytest.approx(2 / 32)
    assert mcnemar_exact(1, 9).p_value == pytest.approx(2 * 11 / 1024)
    assert mcnemar_exact(9, 1).p_value == mcnemar_exact(1, 9).p_value
    assert mcnemar_exact(5, 5).p_value == 1.0
    assert mcnemar_exact(0, 0).p_value == 1.0


# --- bootstrap ----------------------------------------------------------------------


def test_bootstrap_identical_conditions_give_zero_interval() -> None:
    a = [True, False, True, True] * 25
    result = paired_bootstrap(a, a, resamples=500)
    assert (result.difference, result.low, result.high) == (0.0, 0.0, 0.0)


def test_bootstrap_is_reproducible_and_brackets_the_estimate() -> None:
    a = [i % 3 == 0 for i in range(200)]
    b = [i % 2 == 0 for i in range(200)]
    first = paired_bootstrap(a, b, resamples=2000, seed=7)
    again = paired_bootstrap(a, b, resamples=2000, seed=7)
    assert first == again
    assert first.low <= first.difference <= first.high
    assert first.difference == pytest.approx(sum(b) / 200 - sum(a) / 200)


def test_clustering_stops_copies_from_shrinking_the_interval() -> None:
    a = [i % 3 == 0 for i in range(60)]
    b = [i % 2 == 0 for i in range(60)]
    base = paired_bootstrap(a, b, resamples=4000, seed=1)
    # The same 60 questions, each repeated 4 times (like 4 near-identical variants).
    a4 = [x for x in a for _ in range(4)]
    b4 = [x for x in b for _ in range(4)]
    ids = [i for i in range(60) for _ in range(4)]
    naive = paired_bootstrap(a4, b4, resamples=4000, seed=1)
    clustered = paired_bootstrap(a4, b4, clusters=ids, resamples=4000, seed=1)
    width = base.high - base.low
    assert naive.high - naive.low < 0.75 * width  # treats copies as new evidence
    assert clustered.high - clustered.low == pytest.approx(width, rel=0.15)
    assert clustered.clusters == 60


def test_bootstrap_checks_cluster_length() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap([True, False], [True, True], clusters=[1])


# --- kappa --------------------------------------------------------------------------


def test_kappa_textbook_example() -> None:
    # 2x2 table [[20, 5], [10, 15]]: observed 0.70, expected 0.50, kappa 0.40.
    x = ["y"] * 25 + ["n"] * 25
    y = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(x, y) == pytest.approx(0.4)


def test_kappa_perfect_and_undefined() -> None:
    assert cohen_kappa(["a", "b", "c"], ["a", "b", "c"]) == pytest.approx(1.0)
    assert math.isnan(cohen_kappa(["a", "a"], ["a", "a"]))


# --- power --------------------------------------------------------------------------


def test_power_without_a_difference_stays_below_alpha() -> None:
    assert mcnemar_power(200, 0.075, 0.075) <= 0.05


def test_power_grows_with_sample_size() -> None:
    small = mcnemar_power(100, 0.05, 0.10)
    large = mcnemar_power(400, 0.05, 0.10)
    assert 0 < small < large < 1


def test_mde_is_close_to_the_normal_approximation() -> None:
    # Normal approximation: (1.96 + 0.84) * sqrt(0.15 / 200) ~= 0.077.
    mde = minimum_detectable_effect(200, 0.15)
    assert mde is not None
    assert 0.06 < mde < 0.10
    assert mcnemar_power(200, (0.15 - mde) / 2, (0.15 + mde) / 2) >= 0.8


def test_mde_none_when_too_few_disagreements() -> None:
    assert minimum_detectable_effect(20, 0.05) is None


def test_power_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["power", "--n", "200", "--discordant", "0.15"]) == 0
    out = capsys.readouterr().out
    assert "minimum detectable difference" in out and "percentage points" in out
    assert main(["power", "--n", "20", "--discordant", "0.05"]) == 1
