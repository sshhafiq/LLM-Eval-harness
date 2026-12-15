"""Statistical helpers for comparing experiment results.

All functions are deterministic given ``seed`` and use only the standard
library:

- :func:`bootstrap_ci` — percentile bootstrap confidence interval for a mean.
- :func:`paired_permutation_test` — exact-ish paired test for whether two
  per-example score lists have different means.
- :func:`win_rate` — head-to-head win/tie/loss counts for two score lists.
- :func:`summarize` — mean, median, stdev, min, and max of one score list.
- :func:`percentile` — a single percentile of one score list.
- :func:`interquartile_range` — spread between the 25th and 75th percentiles.
- :func:`median_absolute_deviation` — median distance from the median.
- :func:`standard_error` — standard error of the mean of one score list.
- :func:`coefficient_of_variation` — stdev relative to the mean of one list.
- :func:`value_range` — difference between the max and min of one list.
- :func:`population_variance` — variance of one list, denominator n.
- :func:`root_mean_square` — square root of the mean of squared values.
- :func:`winsorized_mean` — mean after clamping extreme values to percentiles.
- :func:`skewness` — asymmetry of one score list around its mean.
- :func:`outlier_count` — values outside the Tukey IQR fences of one list.
- :func:`percentile_rank` — share of values at or below a given score.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import List, Sequence


def _check_paired(a: Sequence[float], b: Sequence[float]) -> None:
    if len(a) != len(b):
        raise ValueError(f"paired inputs must have equal length ({len(a)} != {len(b)})")
    if not a:
        raise ValueError("inputs must be non-empty")


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of ``values``.

    Resamples with replacement ``n_resamples`` times, takes the mean of each
    resample, and returns the ``(1 - ci) / 2`` and ``1 - (1 - ci) / 2``
    percentiles.  Deterministic for a fixed ``seed``.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if not 0.0 < ci < 1.0:
        raise ValueError("ci must be in (0, 1)")
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100 for a stable interval")

    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        statistics.mean(rng.choices(values, k=n)) for _ in range(n_resamples)
    )
    tail = (1.0 - ci) / 2.0
    lo_idx = max(0, min(n_resamples - 1, int(tail * n_resamples)))
    hi_idx = max(0, min(n_resamples - 1, int((1.0 - tail) * n_resamples)))
    return means[lo_idx], means[hi_idx]


def paired_permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> float:
    """Two-sided paired permutation test for a difference in means.

    For each resample, the sign of every paired difference is flipped with
    probability 0.5; the p-value is the fraction of resamples whose absolute
    mean difference is at least as large as the observed one (with the
    observed arrangement counted, so p is never exactly 0).

    Returns a p-value in (0, 1].  Small p suggests the means genuinely differ.
    """
    a, b = list(a), list(b)
    _check_paired(a, b)
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(statistics.mean(diffs))

    rng = random.Random(seed)
    extreme = 1  # count the observed arrangement itself
    for _ in range(n_resamples):
        permuted = [d if rng.random() < 0.5 else -d for d in diffs]
        if abs(statistics.mean(permuted)) >= observed:
            extreme += 1
    return extreme / (n_resamples + 1)


def win_rate(a: Sequence[float], b: Sequence[float]) -> dict:
    """Head-to-head comparison of two per-example score lists.

    Returns counts of examples where ``a`` beats ``b``, ``b`` beats ``a``,
    and ties, plus ``win_rate_a`` (fraction of non-tied examples won by ``a``,
    or 0.5 when every example ties).
    """
    a, b = list(a), list(b)
    _check_paired(a, b)
    a_wins = sum(1 for x, y in zip(a, b) if x > y)
    b_wins = sum(1 for x, y in zip(a, b) if y > x)
    ties = len(a) - a_wins - b_wins
    decisive = a_wins + b_wins
    return {
        "a_wins": a_wins,
        "b_wins": b_wins,
        "ties": ties,
        "win_rate_a": a_wins / decisive if decisive else 0.5,
    }


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Standardized mean difference of two independent score lists.

    Uses the pooled standard deviation. Returns 0.0 when both lists are
    constant (no variance to standardize by) instead of dividing by zero.
    Positive values mean ``a`` scores higher on average than ``b``.
    """
    a, b = list(a), list(b)
    if not a or not b:
        raise ValueError("inputs must be non-empty")
    n_a, n_b = len(a), len(b)
    var_a = statistics.variance(a) if n_a > 1 else 0.0
    var_b = statistics.variance(b) if n_b > 1 else 0.0
    pooled = ((n_a - 1) * var_a + (n_b - 1) * var_b) / max(1, n_a + n_b - 2)
    if pooled <= 0.0:
        return 0.0
    return (statistics.mean(a) - statistics.mean(b)) / (pooled ** 0.5)


def percentile(values: Sequence[float], p: float) -> float:
    """The ``p``-th percentile of ``values`` (0 <= p <= 100).

    Uses linear interpolation between the closest ranks, the same method
    as the default in numpy. A single value returns itself for any ``p``.
    """
    values = sorted(values)
    if not values:
        raise ValueError("values must be non-empty")
    if not 0.0 <= p <= 100.0:
        raise ValueError("p must be in [0, 100]")
    if len(values) == 1:
        return float(values[0])
    rank = (p / 100.0) * (len(values) - 1)
    low = int(rank)
    high = min(low + 1, len(values) - 1)
    frac = rank - low
    return float(values[low] + (values[high] - values[low]) * frac)


def interquartile_range(values: Sequence[float]) -> float:
    """Difference between the 75th and 25th percentiles of ``values``.

    A robust spread measure that ignores outliers in either tail. A
    single value (or a constant list) has an IQR of 0.0.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    return percentile(values, 75) - percentile(values, 25)


def median_absolute_deviation(values: Sequence[float]) -> float:
    """Median of the absolute deviations from the median of ``values``.

    A robust spread measure: unlike the standard deviation it barely
    moves when a single outlier lands in the tail. A single value (or a
    constant list) has a MAD of 0.0.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    med = statistics.median(values)
    return float(statistics.median([abs(v - med) for v in values]))


def trimmed_mean(values: Sequence[float], proportion: float = 0.1) -> float:
    """Mean after dropping the lowest and highest ``proportion`` of values.

    A robust center estimate: a few outlier scores at either end do not
    drag it the way a plain mean moves. ``proportion`` must be in
    [0, 0.5); at 0.5 or above nothing would be left to average.
    """
    values = sorted(values)
    if not values:
        raise ValueError("values must be non-empty")
    if not 0 <= proportion < 0.5:
        raise ValueError("proportion must be in [0, 0.5)")
    k = int(len(values) * proportion)
    trimmed = values[k:len(values) - k] if k else values
    return float(statistics.mean(trimmed))


def standard_error(values: Sequence[float]) -> float:
    """Standard error of the mean of ``values``.

    The sample standard deviation divided by the square root of the
    count. A single value (or a constant list) has a standard error
    of 0.0, since there is no measured spread to scale.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if len(values) == 1:
        return 0.0
    return float(statistics.stdev(values) / (len(values) ** 0.5))


def coefficient_of_variation(values: Sequence[float]) -> float:
    """Sample standard deviation of ``values`` divided by its mean.

    A scale-free spread measure, handy for comparing score lists whose
    means differ. A single value (or a constant list) returns 0.0, and
    so does a list whose mean is 0, where the ratio is undefined.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if len(values) == 1:
        return 0.0
    mean = statistics.mean(values)
    if mean == 0:
        return 0.0
    return float(statistics.stdev(values) / mean)


def value_range(values: Sequence[float]) -> float:
    """Difference between the largest and smallest values in ``values``.

    The simplest spread measure there is. A single value (or a
    constant list) has a range of 0.0.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    return float(max(values) - min(values))


def sample_variance(values: Sequence[float]) -> float:
    """Sample variance of ``values`` (Bessel-corrected, denominator n - 1).

    A single value (or a constant list) has a variance of 0.0, matching
    the convention the other helpers here use for degenerate inputs.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if len(values) == 1:
        return 0.0
    return float(statistics.variance(values))


def population_variance(values: Sequence[float]) -> float:
    """Population variance of ``values`` (denominator n, not n - 1).

    Use this when the list is the whole population rather than a
    sample of it; for a sample, :func:`sample_variance` is the
    unbiased estimate. A single value (or a constant list) has a
    variance of 0.0.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    return float(statistics.pvariance(values))


def root_mean_square(values: Sequence[float]) -> float:
    """Square root of the mean of the squared values in ``values``.

    A magnitude measure that weights larger scores more heavily than a
    plain mean does, handy for error-like scores where big misses should
    stand out. A single value returns its absolute value.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    return float((sum(v * v for v in values) / len(values)) ** 0.5)


def geometric_mean(values: Sequence[float]) -> float:
    """Geometric mean of ``values``, for ratio-like scores.

    Every value must be positive: the geometric mean is undefined for
    zero or negative inputs, so those raise ``ValueError`` instead of
    returning a misleading number. A single value returns itself.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if any(v <= 0 for v in values):
        raise ValueError("geometric mean requires positive values")
    return float(statistics.geometric_mean(values))


def harmonic_mean(values: Sequence[float]) -> float:
    """Harmonic mean of ``values``, for averaging rates and ratios.

    Every value must be positive, like the geometric mean: a zero or
    negative input raises ``ValueError``. A single value returns itself,
    and equal values return that value.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if any(v <= 0 for v in values):
        raise ValueError("harmonic mean requires positive values")
    return float(statistics.harmonic_mean(values))


def midrange(values: Sequence[float]) -> float:
    """Midrange of ``values``: the mean of its minimum and maximum.

    A quick centre estimate from just the extremes, useful as a sanity
    check alongside the median when a score list is short. A single
    value, or a constant list, returns that value.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    return float((min(values) + max(values)) / 2)


def z_scores(values: Sequence[float]) -> list[float]:
    """Z-scores of ``values`` against their own mean and sample stdev.

    Each score comes back as its distance from the mean in standard
    deviations, which makes outlier runs easy to spot in a score list.
    A single value, or a constant list, has no spread, so every z-score
    is 0.0.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if len(values) == 1:
        return [0.0]
    mean = statistics.mean(values)
    stdev = statistics.stdev(values)
    if stdev == 0.0:
        return [0.0] * len(values)
    return [float((v - mean) / stdev) for v in values]


def mean_absolute_deviation(values: Sequence[float]) -> float:
    """Mean absolute deviation of ``values`` around their own mean.

    The average distance from the mean, in the same units as the scores,
    which makes it a more readable spread measure than variance when
    reporting how consistent a model's scores are. A single value, or
    a constant list, returns 0.0.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    mean = statistics.mean(values)
    return float(statistics.mean(abs(v - mean) for v in values))


def interpercentile_range(
    values: Sequence[float], low: float = 10.0, high: float = 90.0
) -> float:
    """Distance between the ``high`` and ``low`` percentiles of ``values``.

    A robust spread measure for score distributions: unlike the full
    range it ignores the most extreme runs on each side, so one outlier
    run does not dominate the reported spread.
    """
    if not 0.0 <= low < high <= 100.0:
        raise ValueError("percentiles must satisfy 0 <= low < high <= 100")
    return percentile(values, high) - percentile(values, low)


def winsorized_mean(values: Sequence[float], proportion: float = 0.1) -> float:
    """Mean of ``values`` after clamping the extremes to percentiles.

    Values below the ``proportion`` percentile are raised to that
    percentile and values above the ``1 - proportion`` percentile are
    lowered to it, so a few outlier runs still count but cannot drag
    the mean the way they would in a plain average. ``proportion``
    must be in [0, 0.5); at 0 the result is the plain mean.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if not 0 <= proportion < 0.5:
        raise ValueError("proportion must be in [0, 0.5)")
    low = percentile(values, proportion * 100.0)
    high = percentile(values, (1.0 - proportion) * 100.0)
    clamped = [min(max(v, low), high) for v in values]
    return float(statistics.mean(clamped))


def skewness(values: Sequence[float]) -> float:
    """Skewness of ``values``: the population moment ratio m3 / m2 ** 1.5.

    Positive values mean a long right tail (a few unusually high runs),
    negative values a long left tail, and 0.0 a symmetric list. A single
    value, or a constant list, has no spread to be asymmetric, so it
    returns 0.0.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if len(values) == 1:
        return 0.0
    mean = statistics.mean(values)
    m2 = statistics.mean((v - mean) ** 2 for v in values)
    if m2 == 0.0:
        return 0.0
    m3 = statistics.mean((v - mean) ** 3 for v in values)
    return float(m3 / (m2 ** 1.5))


def kurtosis(values: Sequence[float]) -> float:
    """Excess kurtosis of ``values``: the population ratio m4 / m2 ** 2 - 3.

    Positive values mean heavier tails than a normal distribution (more
    extreme outlier runs), negative values thinner tails, and 0.0 the
    same tail weight as a normal. A single value, or a constant list,
    has no spread, so it returns 0.0.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if len(values) == 1:
        return 0.0
    mean = statistics.mean(values)
    m2 = statistics.mean((v - mean) ** 2 for v in values)
    if m2 == 0.0:
        return 0.0
    m4 = statistics.mean((v - mean) ** 4 for v in values)
    return float(m4 / (m2 ** 2) - 3.0)


def outlier_count(values: Sequence[float], k: float = 1.5) -> int:
    """Count of ``values`` outside the Tukey fences Q1 - k*IQR, Q3 + k*IQR.

    The usual quick check for how many runs in a score list look like
    outliers rather than ordinary spread. ``k`` is the fence width in
    IQRs (1.5 is the standard box-plot rule) and must be positive. A
    constant list has IQR 0, so its fences sit on the value itself and
    nothing counts as an outlier.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if k <= 0:
        raise ValueError("k must be positive")
    q1 = percentile(values, 25)
    q3 = percentile(values, 75)
    spread = q3 - q1
    low = q1 - k * spread
    high = q3 + k * spread
    return sum(1 for v in values if v < low or v > high)


def outlier_values(values: Sequence[float], k: float = 1.5) -> list[float]:
    """The values themselves outside the Tukey fences used by outlier_count.

    Returns them in input order, so a caller can see which runs were
    flagged instead of only how many. ``k`` follows the same rule as
    in :func:`outlier_count` and must be positive.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if k <= 0:
        raise ValueError("k must be positive")
    q1 = percentile(values, 25)
    q3 = percentile(values, 75)
    spread = q3 - q1
    low = q1 - k * spread
    high = q3 + k * spread
    return [v for v in values if v < low or v > high]


def summarize(values: Sequence[float]) -> dict:
    """Mean, median, standard deviation, min, max, and count for a score list."""
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "n": len(values),
    }


def outlier_share(values: Sequence[float], k: float = 1.5) -> float:
    """Fraction of ``values`` outside the Tukey fences used by outlier_count.

    The share form of :func:`outlier_count`: 0.0 when nothing is flagged
    and 1.0 when every value sits outside the fences, so runs of
    different sizes can be compared directly. ``k`` follows the same
    rule as in :func:`outlier_count` and must be positive.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    return outlier_count(values, k=k) / len(values)


def percentile_rank(values: Sequence[float], score: float) -> float:
    """Share of ``values`` that are at or below ``score``.

    The rank form of :func:`percentile`: 0.0 when ``score`` is below
    every value, 1.0 when it is at or above every value, and 0.5 when
    it sits at the median of a symmetric list. Handy for reporting
    where a single run landed inside a baseline distribution.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    return sum(1 for v in values if v <= score) / len(values)


def share_within(values: Sequence[float], low: float, high: float) -> float:
    """Share of ``values`` inside the inclusive range [``low``, ``high``].

    Handy for pass-band reporting: what fraction of runs landed between
    a floor and a ceiling score. 0.0 when nothing falls in the band and
    1.0 when everything does. ``low`` must not exceed ``high``.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if low > high:
        raise ValueError("low must not exceed high")
    return sum(1 for v in values if low <= v <= high) / len(values)


def share_above(values: Sequence[float], threshold: float) -> float:
    """Share of values strictly above ``threshold`` (0.0 for empty input)."""
    values = list(values)
    if not values:
        return 0.0
    return sum(1 for v in values if v > threshold) / len(values)


def count_within(values: Sequence[float], low: float, high: float) -> int:
    """Count of ``values`` inside the inclusive range [``low``, ``high``].

    The count form of :func:`share_within`: handy when a report needs
    the raw number of runs in a pass band as well as the fraction.
    ``low`` must not exceed ``high``.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if low > high:
        raise ValueError("low must not exceed high")
    return sum(1 for v in values if low <= v <= high)


def share_below(values: Sequence[float], threshold: float) -> float:
    """Share of values strictly below ``threshold`` (0.0 for empty input)."""
    values = list(values)
    if not values:
        return 0.0
    return sum(1 for v in values if v < threshold) / len(values)


def count_below(values: Sequence[float], threshold: float) -> int:
    """Count of values strictly below ``threshold`` (0 for empty input).

    The count form of :func:`share_below`: handy when a report needs
    the raw number of runs under a floor as well as the fraction.
    """
    return sum(1 for v in values if v < threshold)


def count_above(values: Sequence[float], threshold: float) -> int:
    """Count of values strictly above ``threshold`` (0 for empty input).

    The count form of :func:`share_above`: handy when a report needs
    the raw number of runs over a bar as well as the fraction.
    """
    return sum(1 for v in values if v > threshold)


def count_at_least(values: Sequence[float], threshold: float) -> int:
    """Count of values at or above ``threshold`` (0 for empty input).

    The inclusive form of :func:`count_above`: handy when a report
    needs the raw number of runs meeting a bar, where meeting it
    exactly should count as passing rather than falling short.
    """
    return sum(1 for v in values if v >= threshold)


def count_at_most(values: Sequence[float], threshold: float) -> int:
    """Count of values at or below ``threshold`` (0 for empty input).

    The inclusive form of :func:`count_below`: handy when a report
    needs the raw number of runs under a ceiling, where landing
    exactly on the ceiling should count as within budget.
    """
    return sum(1 for v in values if v <= threshold)


def count_outside(values: Sequence[float], low: float, high: float) -> int:
    """Count of ``values`` outside the inclusive range [``low``, ``high``].

    The complement of :func:`count_within`: handy when a report needs
    the raw number of runs that fell outside a pass band, rather than
    deriving it by subtracting the inside count from the total.
    ``low`` must not exceed ``high``.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")
    if low > high:
        raise ValueError("low must not exceed high")
    return sum(1 for v in values if v < low or v > high)


def share_outside(values: Sequence[float], low: float, high: float) -> float:
    """Share of ``values`` outside the inclusive range [``low``, ``high``].

    The share form of :func:`count_outside` and the complement of
    :func:`share_within`: handy when a report needs the fraction of
    runs that fell outside a pass band. Returns 0.0 for empty input.
    ``low`` must not exceed ``high``.
    """
    values = list(values)
    if not values:
        return 0.0
    if low > high:
        raise ValueError("low must not exceed high")
    return sum(1 for v in values if v < low or v > high) / len(values)

def share_at_least(values: Sequence[float], threshold: float) -> float:
    """Share of values at or above ``threshold`` (0.0 for empty input).

    The share form of :func:`count_at_least`: handy when a report
    needs the fraction of runs meeting a bar, where meeting it
    exactly should count as passing rather than falling short.
    """
    values = list(values)
    if not values:
        return 0.0
    return sum(1 for v in values if v >= threshold) / len(values)


def share_at_most(values: Sequence[float], threshold: float) -> float:
    """Share of values at or below ``threshold`` (0.0 for empty input).

    The share form of :func:`count_at_most`: handy when a report
    needs the fraction of runs under a ceiling, where landing
    exactly on the ceiling should count as within budget.
    """
    values = list(values)
    if not values:
        return 0.0
    return sum(1 for v in values if v <= threshold) / len(values)

def count_distinct(values: Sequence[float]) -> int:
    """Count of distinct values in ``values`` (0 for empty input).

    Handy when a report needs to know whether scores are spread
    across many outcomes or clustered on a few repeated values,
    which a mean or median alone will not show.
    """
    return len(set(values))

def share_distinct(values: Sequence[float]) -> float:
    """Share of values that are distinct (0.0 for empty input).

    The share form of :func:`count_distinct`: 1.0 when every score
    is unique and lower as repeats pile up, which makes run-to-run
    diversity comparable across different sample sizes.
    """
    values = list(values)
    if not values:
        return 0.0
    return len(set(values)) / len(values)

def count_duplicates(values: Sequence[float]) -> int:
    """Count of values that repeat an earlier value (0 for empty input).

    The repeat counterpart to :func:`count_distinct`: each occurrence
    past the first of a value counts once, so a run of identical
    scores scores high here even though its distinct count is 1.
    Handy for spotting degenerate outputs, like a model returning
    the same answer for every prompt.
    """
    values = list(values)
    return len(values) - len(set(values))



def share_duplicates(values: Sequence[float]) -> float:
    """Share of values that repeat an earlier value (0.0 for empty input).

    The share form of :func:`count_duplicates`: comparable across
    sample sizes, so a run where half the outputs are repeats reads
    the same whether it has ten prompts or a thousand.
    """
    values = list(values)
    if not values:
        return 0.0
    return count_duplicates(values) / len(values)


def count_singletons(values: Sequence[float]) -> int:
    """Count of values that occur exactly once (0 for empty input).

    The complement to :func:`count_duplicates`: duplicates count
    the repeats, while singletons count the one-off outcomes a run
    produced only a single time. A high singleton count with a low
    duplicate count points at varied outputs; the reverse points
    at a model stuck repeating itself.
    """
    values = list(values)
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return sum(1 for n in counts.values() if n == 1)


def share_singletons(values: Sequence[float]) -> float:
    """Share of values that occur exactly once (0.0 for empty input).

    The share form of :func:`count_singletons`: comparable across
    sample sizes, so a run where most outputs are one-offs reads
    the same whether it has ten prompts or a thousand.
    """
    values = list(values)
    if not values:
        return 0.0
    return count_singletons(values) / len(values)

def count_repeated_values(values: Sequence[float]) -> int:
    """Count of distinct values that occur more than once (0 for empty input).

    Distinct from :func:`count_duplicates`, which counts every extra
    occurrence: a value repeated ten times contributes ten there but
    only one here. Useful for asking how many different outputs a
    model fell back to repeating, rather than how often it repeated.
    """
    values = list(values)
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return sum(1 for n in counts.values() if n > 1)


def share_repeated_values(values: Sequence[float]) -> float:
    """Share of distinct values that occur more than once (0.0 for empty input).

    The share form of :func:`count_repeated_values`: comparable
    across sample sizes, so a run where half the distinct outputs
    were repeated reads the same at any scale.
    """
    values = list(values)
    if not values:
        return 0.0
    distinct = len(set(values))
    return count_repeated_values(values) / distinct if distinct else 0.0


def most_common_value(values: Sequence[float]) -> float | None:
    """Most frequent value in ``values`` (None for empty input).

    Ties break toward the smallest value so the result is stable
    regardless of input order. Handy for spotting the score a model
    lands on most often, which a mean can hide when outputs cluster
    on one repeated answer.
    """
    values = list(values)
    if not values:
        return None
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return min(counts, key=lambda v: (-counts[v], v))


def least_common_value(values: Sequence[float]) -> float | None:
    """Least frequent value in ``values`` (None for empty input).

    Ties break toward the smallest value so the result is stable
    regardless of input order. The counterpart to
    :func:`most_common_value`: useful for spotting the rare score
    a model only landed on once in a while.
    """
    values = list(values)
    if not values:
        return None
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return min(counts, key=lambda v: (counts[v], v))

def mode_frequency(values: Sequence[float]) -> int:
    """Frequency of the most common value (0 for empty input).

    The count behind :func:`most_common_value`: knowing which score
    a model lands on most often is only half the picture, and how
    often it lands there shows whether that mode is a mild lean or
    a near-constant fallback.
    """
    values = list(values)
    if not values:
        return 0
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return max(counts.values())

def mode_share(values: Sequence[float]) -> float:
    """Share of values equal to the most common value (0.0 if empty).

    The share form of :func:`mode_frequency`: a mode that appears
    three times means something very different in five runs than in
    five hundred, and the share puts that dominance on a common
    scale across eval sets of different sizes.
    """
    values = list(values)
    if not values:
        return 0.0
    return mode_frequency(values) / len(values)


def least_common_frequency(values: Sequence[float]) -> int:
    """Frequency of the least common value (0 for empty input).

    The count behind :func:`least_common_value`: knowing which score
    is rarest is only half the picture, and how often it appears
    shows whether it is a true one-off or just the tail of a spread.
    """
    values = list(values)
    if not values:
        return 0
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return min(counts.values())


def least_common_share(values: Sequence[float]) -> float:
    """Share of values equal to the least common value (0.0 if empty).

    The share form of :func:`least_common_frequency`: a rarest score
    seen once means something different in six runs than in six
    hundred, and the share puts that rarity on a common scale.
    """
    values = list(values)
    if not values:
        return 0.0
    return least_common_frequency(values) / len(values)


def distinct_values(values: Sequence[float]) -> list[float]:
    """Sorted list of the distinct values seen (empty for empty input).

    The list form behind :func:`count_distinct`: a count says how
    spread out the scores are, while the actual distinct values are
    what a report or a bucketing step needs to work with.
    """
    return sorted(set(values))


def duplicate_values(values: Sequence[float]) -> list[float]:
    """Sorted list of values that appear more than once.

    The list form behind :func:`count_duplicates`: a count says how
    much repetition there is, while the actual repeated scores are
    what an audit of tied or copy-pasted results needs to inspect.
    Empty when every value is unique or the input is empty.
    """
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return sorted(value for value, n in counts.items() if n > 1)

def singleton_values(values: Sequence[float]) -> list[float]:
    """Sorted list of values that appear exactly once.

    The list form behind :func:`count_singletons`: a count says how
    many one-off scores there are, while the actual values are what
    a spot check of unique results needs to inspect. Empty when
    every value repeats or the input is empty.
    """
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return sorted(value for value, n in counts.items() if n == 1)


def repeated_values(values: Sequence[float]) -> list[float]:
    """Sorted list of values that appear at least twice.

    The list form behind :func:`count_repeated_values`: a count says
    how many distinct scores repeat, while the actual values are what
    a tie audit needs to inspect. Empty when every value is unique
    or the input is empty.
    """
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return sorted(value for value, n in counts.items() if n >= 2)


def value_frequencies(values: Sequence[float]) -> dict[float, int]:
    """Map of each distinct value to how often it appears.

    The table behind the mode and rarity helpers: a single mode or
    rarest value hides the rest of the distribution, while the full
    frequency map is what a histogram or tie audit works from. Keys
    are sorted by value; empty for empty input.
    """
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def value_shares(values: Sequence[float]) -> dict[float, float]:
    """Map of each distinct value to its share of all values.

    The share form of :func:`value_frequencies`: raw counts depend on
    sample size, while shares are comparable across runs of different
    sizes. Keys are sorted by value; empty for empty input.
    """
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    total = len(values)
    if not total:
        return {}
    return {value: counts[value] / total for value in sorted(counts)}


def values_by_frequency(values: Sequence[float]) -> list[float]:
    """Distinct values ordered by frequency, most frequent first.

    The ranking form of :func:`value_frequencies`: a frequency map
    still needs sorting before a report can lead with the scores that
    dominate a run. Ties break by value so the order is stable.
    Empty for empty input.
    """
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return sorted(counts, key=lambda value: (-counts[value], value))



def values_by_share(values: Sequence[float]) -> list[float]:
    """Distinct values ordered by share of the sample, largest first.

    The ranking form of :func:`value_shares`: shares put runs of
    different sizes on the same scale, so a report can lead with the
    scores that dominate regardless of sample size. Ties break by
    value so the order is stable. Empty for empty input.
    """
    shares = value_shares(values)
    return sorted(shares, key=lambda value: (-shares[value], value))


def values_by_rarity(values: Sequence[float]) -> list[float]:
    """Distinct values ordered by frequency, rarest first.

    The reverse ranking of :func:`values_by_frequency`: a report on
    the dominant scores leads with the mode, while a coverage audit
    leads with the scores a run barely produced. Ties break by value
    so the order is stable. Empty for empty input.
    """
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return sorted(counts, key=lambda value: (counts[value], value))



def frequency_range(values: Sequence[float]) -> int:
    """Gap between the most and least frequent distinct values.

    A single number for how uneven a distribution is: zero means
    every distinct score appears equally often, while a large gap
    flags a run dominated by a few repeated scores. Returns 0 for
    empty input or a single distinct value.
    """
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    if len(counts) < 2:
        return 0
    return max(counts.values()) - min(counts.values())


def share_range(values: Sequence[float]) -> float:
    """Gap between the largest and smallest value shares.

    The share form of :func:`frequency_range`: shares are comparable
    across runs of different sizes, so the gap shows how uneven a
    distribution is without depending on the sample size. Returns
    0.0 for empty input or a single distinct value.
    """
    shares = value_shares(values)
    if len(shares) < 2:
        return 0.0
    return max(shares.values()) - min(shares.values())


def rarest_value(values: Sequence[float]) -> float | None:
    """Least frequent distinct value, or None for empty input.

    The single-value form of :func:`values_by_rarity`: a coverage
    audit often only needs the score a run produced least often.
    Ties break by value so the result is stable. Returns None for
    empty input.
    """
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    if not counts:
        return None
    return min(counts, key=lambda value: (counts[value], value))


def most_common_value(values: Sequence[float]) -> float | None:
    """Most frequent distinct value, or None for empty input.

    The single-value form of :func:`values_by_frequency`: a summary
    header often only needs the score a run produced most often.
    Ties break by value so the result is stable. Returns None for
    empty input.
    """
    counts: dict[float, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    if not counts:
        return None
    return min(counts, key=lambda value: (-counts[value], value))


def frequency_of(values: Sequence[float], target: float) -> int:
    """How many times one value appears in a score list.

    The lookup form of the frequency table: a drill-down on a single
    score (how often did the run land exactly here) without building
    the whole distribution first. Returns 0 when the value is absent.
    """
    return sum(1 for value in values if value == target)


def share_of(values: Sequence[float], target: float) -> float:
    """Fraction of a score list equal to one value.

    The share form of :func:`frequency_of`: a drill-down that needs
    the weight of a single score in the sample (how much of the run
    landed exactly here) rather than the raw count. Returns 0.0 for
    empty input or when the value is absent.
    """
    if not values:
        return 0.0
    return frequency_of(values, target) / len(values)


def median_frequency(values: Sequence[float]) -> float:
    """Median frequency across the distinct values in a sample.

    Complements :func:`frequency_range`: the range shows how uneven
    the extremes are, while the median frequency shows what a typical
    distinct score's count looks like, which is steadier when one
    score dominates. Returns 0.0 for empty input.
    """
    counts = sorted(value_frequencies(values).values())
    if not counts:
        return 0.0
    mid = len(counts) // 2
    if len(counts) % 2:
        return float(counts[mid])
    return (counts[mid - 1] + counts[mid]) / 2


def mean_frequency(values: Sequence[float]) -> float:
    """Mean frequency across the distinct values in a sample.

    Complements :func:`median_frequency`: the median resists a single
    dominant score, while the mean reflects the total sample size over
    the distinct count, which is what a quick coverage check wants.
    Returns 0.0 for empty input.
    """
    counts = value_frequencies(values)
    if not counts:
        return 0.0
    return sum(counts.values()) / len(counts)


def frequency_variance(values: Sequence[float]) -> float:
    """Population variance of the frequencies of distinct values.

    Complements :func:`mean_frequency` and :func:`median_frequency`:
    those locate the typical count, while the variance shows how
    uneven the counts are around it, which is what a dominance check
    needs when one score may be swamping the rest. Returns 0.0 for
    empty input or when every distinct value appears equally often.
    """
    counts = list(value_frequencies(values).values())
    if not counts:
        return 0.0
    mean = sum(counts) / len(counts)
    return sum((count - mean) ** 2 for count in counts) / len(counts)


def frequency_stddev(values: Sequence[float]) -> float:
    """Population standard deviation of distinct values' frequencies.

    The square root of :func:`frequency_variance`: variance is the
    form that composes in further math, while the standard deviation
    is in count units, which is the form a dominance check compares
    directly against a typical frequency. Returns 0.0 for empty input
    or when every distinct value appears equally often.
    """
    return frequency_variance(values) ** 0.5


def frequency_coefficient_of_variation(values: Sequence[float]) -> float:
    """Frequency spread relative to the typical frequency.

    The ratio of :func:`frequency_stddev` to :func:`mean_frequency`:
    the raw spread depends on how large the sample is, while this
    ratio is scale free, so dominance in a small run and a large run
    can be compared directly. Returns 0.0 for empty input or when
    every distinct value appears equally often.
    """
    mean = mean_frequency(values)
    if not mean:
        return 0.0
    return frequency_stddev(values) / mean


def frequency_mean_absolute_deviation(values: Sequence[float]) -> float:
    """Mean absolute deviation of distinct values' frequencies.

    The average distance between each distinct value's frequency and
    :func:`mean_frequency`: unlike :func:`frequency_variance` it stays
    in count units and is not dominated by one very frequent value,
    which makes it a steadier dominance signal on small samples.
    Returns 0.0 for empty input or when every distinct value appears
    equally often.
    """
    counts = list(value_frequencies(values).values())
    if not counts:
        return 0.0
    mean = sum(counts) / len(counts)
    return sum(abs(count - mean) for count in counts) / len(counts)


def frequency_median_absolute_deviation(values: Sequence[float]) -> float:
    """Median absolute deviation of distinct values' frequencies.

    The median distance between each distinct value's frequency and
    :func:`median_frequency`: the median form is even steadier than
    :func:`frequency_mean_absolute_deviation` on small samples, since
    a single very frequent value moves neither the centre nor the
    typical gap. Returns 0.0 for empty input or when every distinct
    value appears equally often.
    """
    counts = list(value_frequencies(values).values())
    if not counts:
        return 0.0
    centre = statistics.median(counts)
    return float(statistics.median([abs(count - centre) for count in counts]))


def frequency_interquartile_range(values: Sequence[float]) -> float:
    """Interquartile range of distinct values' frequencies.

    The gap between the third and first quartiles of the frequency
    distribution: it describes the spread of the middle half of the
    counts, so one very frequent or very rare value cannot stretch
    it the way :func:`frequency_range` stretches. Returns 0.0 for
    empty input, a single distinct value, or uniform frequencies.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    q1, _, q3 = statistics.quantiles(counts, n=4, method="inclusive")
    return float(q3 - q1)



def frequency_quartile_coefficient(values: Sequence[float]) -> float:
    """Quartile coefficient of dispersion for distinct values' frequencies.

    The interquartile range scaled by the sum of the quartiles:
    unlike :func:`frequency_interquartile_range` it is scale free,
    so frequency spread in a small run and a large run can be
    compared directly. Returns 0.0 for empty input, a single
    distinct value, or uniform frequencies.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    q1, _, q3 = statistics.quantiles(counts, n=4, method="inclusive")
    if not (q3 + q1):
        return 0.0
    return float((q3 - q1) / (q3 + q1))


def frequency_midhinge(values: Sequence[float]) -> float:
    """Midhinge of distinct values' frequencies.

    The average of the first and third quartiles of the frequency
    distribution: a centre estimate that, unlike the mean frequency,
    is not pulled by one very frequent or very rare value. Returns
    0.0 for empty input or a single distinct value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    q1, _, q3 = statistics.quantiles(counts, n=4, method="inclusive")
    return float((q1 + q3) / 2.0)


def frequency_trimean(values: Sequence[float]) -> float:
    """Trimean of distinct values' frequencies.

    A weighted centre of the frequency distribution, (Q1 + 2 *
    median + Q3) / 4: it uses more of the distribution than the
    midhinge while still resisting one very frequent or very rare
    value. Returns 0.0 for empty input or a single distinct value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    q1, median, q3 = statistics.quantiles(counts, n=4, method="inclusive")
    return float((q1 + 2.0 * median + q3) / 4.0)


def frequency_quartile_skewness(values: Sequence[float]) -> float:
    """Bowley skewness of distinct values' frequencies.

    (Q3 + Q1 - 2 * median) / (Q3 - Q1): positive when the upper half
    of the frequency distribution stretches further than the lower
    half, negative when the lower half does. Returns 0.0 for empty
    input, a single distinct value, or zero interquartile range.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    q1, median, q3 = statistics.quantiles(counts, n=4, method="inclusive")
    spread = q3 - q1
    if spread == 0:
        return 0.0
    return float((q3 + q1 - 2.0 * median) / spread)


def frequency_quartile_deviation(values: Sequence[float]) -> float:
    """Semi-interquartile range of distinct values' frequencies.

    Half the distance between the first and third frequency
    quartiles: a typical distance from the median frequency that
    ignores the most and least repeated values. Returns 0.0 for
    empty input or a single distinct value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    q1, _, q3 = statistics.quantiles(counts, n=4, method="inclusive")
    return float((q3 - q1) / 2.0)

def frequency_entropy(values: Sequence[float]) -> float:
    """Shannon entropy, in bits, of distinct values' frequencies.

    High when values repeat evenly and low when one value dominates:
    a quick read on whether a score distribution is spread across
    many answers or collapsed onto a few. Returns 0.0 for empty
    input or a single distinct value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    total = float(sum(counts))
    entropy = 0.0
    for count in counts:
        share = count / total
        entropy -= share * math.log2(share)
    return float(entropy)

def normalized_frequency_entropy(values: Sequence[float]) -> float:
    """Frequency entropy scaled to the 0 to 1 range.

    Divides :func:`frequency_entropy` by the most entropy the same
    number of distinct values could have, so scores from runs with
    different answer vocabularies stay comparable: 1.0 means every
    distinct value repeats equally often. Returns 0.0 for empty
    input or a single distinct value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    return float(frequency_entropy(values) / math.log2(len(counts)))


def frequency_interquartile_mean(values: Sequence[float]) -> float:
    """Mean of distinct values' frequencies inside the interquartile range.

    Averages only the frequency counts between the first and third
    quartiles: a centre estimate for the typical repeat count that
    ignores both the rarest values and the single dominant one.
    Returns 0.0 for empty input or a single distinct value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    q1, _, q3 = statistics.quantiles(counts, n=4, method="inclusive")
    middle = [count for count in counts if q1 <= count <= q3]
    if not middle:
        return 0.0
    return float(sum(middle) / len(middle))


def frequency_geometric_mean(values: Sequence[float]) -> float:
    """Geometric mean of distinct values' frequencies.

    Multiplicative centre for the repeat counts: it sits below the
    arithmetic mean whenever one value dominates, so it reads as the
    typical repeat count for the bulk of the vocabulary rather than
    for the single most common answer. Returns 0.0 for empty input
    or a single distinct value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    return float(statistics.geometric_mean(counts))


def frequency_harmonic_mean(values: Sequence[float]) -> float:
    """Harmonic mean of distinct values' frequencies.

    Reciprocal centre for the repeat counts: it is pulled down by
    the many values that appear only once, so it reads lower than
    the arithmetic mean whenever the vocabulary has a long tail of
    singletons. Returns 0.0 for empty input or a single distinct
    value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    return float(statistics.harmonic_mean(counts))


def frequency_median(values: Sequence[float]) -> float:
    """Median frequency across distinct values.

    The middle repeat count: half the distinct values repeat at most
    this often, so it reads as the typical repetition level without
    the pull of one dominant answer. Returns 0.0 for empty input or
    a single distinct value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    return float(statistics.median(counts))


def frequency_mode(values: Sequence[float]) -> float:
    """Most common frequency across distinct values.

    The repeat count shared by the largest number of distinct
    values: where frequency_median gives the middle repeat count,
    this gives the one the vocabulary clusters on. Returns 0.0 for
    empty input or a single distinct value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    return float(statistics.mode(counts))


def frequency_minimum(values: Sequence[float]) -> float:
    """Smallest frequency across distinct values.

    The floor of the repeat counts: a minimum of 1 means at least
    one value appears only once, which is where sparse coverage
    shows up first. Returns 0.0 for empty input or a single
    distinct value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    return float(min(counts))



def frequency_maximum(values: Sequence[float]) -> float:
    """Largest frequency across distinct values.

    The ceiling of the repeat counts: this is how often the single
    most common value appears, so it shows how dominant the top
    answer is. Returns 0.0 for empty input or a single distinct
    value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    return float(max(counts))



def frequency_midrange(values: Sequence[float]) -> float:
    """Midpoint between the smallest and largest frequencies.

    The centre of the repeat-count range: it sits halfway between
    the rarest and most common values, so it reads as a quick
    balance point for how skewed the repeats are. Returns 0.0 for
    empty input or a single distinct value.
    """
    counts = list(value_frequencies(values).values())
    if len(counts) < 2:
        return 0.0
    return (min(counts) + max(counts)) / 2
