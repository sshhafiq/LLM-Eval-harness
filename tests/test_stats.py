"""Tests for eval_harness.stats."""

import pytest

from eval_harness.stats import (
    bootstrap_ci,
    cohens_d,
    interquartile_range,
    median_absolute_deviation,
    paired_permutation_test,
    percentile,
    summarize,
    win_rate,
)


def test_bootstrap_ci_constant():
    low, high = bootstrap_ci([0.7] * 50, seed=0)
    assert low == pytest.approx(0.7)
    assert high == pytest.approx(0.7)


def test_bootstrap_ci_contains_mean():
    values = [0.0, 0.0, 1.0, 1.0, 0.5, 0.5]
    low, high = bootstrap_ci(values, n_resamples=2000, seed=123)
    assert low <= 0.5 <= high
    assert low < high


def test_bootstrap_ci_deterministic():
    values = [0.1, 0.4, 0.9, 0.2]
    assert bootstrap_ci(values, seed=5) == bootstrap_ci(values, seed=5)


def test_bootstrap_ci_validation():
    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(ValueError):
        bootstrap_ci([1.0], n_resamples=10)


def test_permutation_identical_samples():
    # Identical paired samples: every permutation has |diff| == 0 == observed.
    p = paired_permutation_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], seed=0)
    assert p == pytest.approx(1.0)


def test_permutation_clear_difference():
    # b is uniformly much better than a -> tiny p-value.
    a = [0.0] * 20
    b = [1.0] * 20
    p = paired_permutation_test(a, b, n_resamples=2000, seed=0)
    assert p < 0.01


def test_permutation_validation():
    with pytest.raises(ValueError):
        paired_permutation_test([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        paired_permutation_test([], [])


def test_win_rate_known():
    result = win_rate([1.0, 2.0, 3.0], [1.0, 1.0, 4.0])
    assert result == {
        "a_wins": 1,
        "b_wins": 1,
        "ties": 1,
        "win_rate_a": pytest.approx(0.5),
    }


def test_win_rate_all_ties():
    result = win_rate([1.0, 1.0], [1.0, 1.0])
    assert result["ties"] == 2
    assert result["win_rate_a"] == pytest.approx(0.5)


def test_summarize():
    summary = summarize([1.0, 2.0, 3.0, 4.0])
    assert summary["mean"] == pytest.approx(2.5)
    assert summary["min"] == 1.0
    assert summary["max"] == 4.0
    assert summary["n"] == 4
    assert summary["stdev"] == pytest.approx(1.2909944487358056)


def test_summarize_single_value():
    assert summarize([5.0])["stdev"] == 0.0


def test_summarize_median():
    assert summarize([1.0, 2.0, 3.0, 4.0])["median"] == pytest.approx(2.5)
    assert summarize([1.0, 2.0, 3.0])["median"] == pytest.approx(2.0)


def test_cohens_d_positive_and_constant():
    assert cohens_d([2.0, 3.0, 4.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert cohens_d([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]) == pytest.approx(-1.0)
    assert cohens_d([0.5, 0.5], [0.5, 0.5]) == 0.0
    with pytest.raises(ValueError, match="non-empty"):
        cohens_d([], [1.0])


def test_percentile_endpoints_and_median():
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 0) == pytest.approx(1.0)
    assert percentile(values, 100) == pytest.approx(4.0)
    assert percentile(values, 50) == pytest.approx(2.5)
    assert percentile([5.0], 90) == pytest.approx(5.0)


def test_interquartile_range():
    assert interquartile_range([1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.5)
    assert interquartile_range([5.0]) == pytest.approx(0.0)
    assert interquartile_range([2.0, 2.0, 2.0]) == pytest.approx(0.0)
    # An outlier in the tail does not move the IQR the way it moves stdev.
    assert interquartile_range([1.0, 2.0, 3.0, 4.0, 100.0]) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        interquartile_range([])


def test_median_absolute_deviation():
    assert median_absolute_deviation([1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.0)
    assert median_absolute_deviation([5.0]) == pytest.approx(0.0)
    assert median_absolute_deviation([2.0, 2.0, 2.0]) == pytest.approx(0.0)
    # An outlier barely moves the MAD, unlike the standard deviation.
    assert median_absolute_deviation([1.0, 2.0, 3.0, 4.0, 100.0]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        median_absolute_deviation([])


def test_percentile_interpolates_and_validates():
    assert percentile([0.0, 10.0], 25) == pytest.approx(2.5)
    # Input order does not matter.
    assert percentile([4.0, 1.0, 3.0, 2.0], 50) == pytest.approx(2.5)
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_trimmed_mean_drops_outliers():
    from eval_harness.stats import trimmed_mean

    values = [1.0, 2.0, 3.0, 4.0, 100.0]
    # proportion 0.2 drops one value from each end: mean of [2, 3, 4]
    assert trimmed_mean(values, 0.2) == 3.0
    assert trimmed_mean(values, 0.0) == 22.0
    assert trimmed_mean([5.0], 0.4) == 5.0


def test_trimmed_mean_validation():
    from eval_harness.stats import trimmed_mean

    with pytest.raises(ValueError):
        trimmed_mean([], 0.1)
    with pytest.raises(ValueError):
        trimmed_mean([1.0, 2.0], 0.5)
    with pytest.raises(ValueError):
        trimmed_mean([1.0, 2.0], -0.1)


def test_coefficient_of_variation_relative_spread():
    from eval_harness.stats import coefficient_of_variation

    # stdev of [1, 2, 3, 4] is about 1.291; divided by mean 2.5.
    assert coefficient_of_variation([1.0, 2.0, 3.0, 4.0]) == pytest.approx(0.5164, abs=1e-3)
    # Doubling every value doubles both stdev and mean, so CV is unchanged.
    assert coefficient_of_variation([2.0, 4.0, 6.0, 8.0]) == pytest.approx(
        coefficient_of_variation([1.0, 2.0, 3.0, 4.0])
    )
    assert coefficient_of_variation([5.0]) == pytest.approx(0.0)
    assert coefficient_of_variation([2.0, 2.0, 2.0]) == pytest.approx(0.0)
    assert coefficient_of_variation([-1.0, 1.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        coefficient_of_variation([])


def test_standard_error_scales_with_spread_and_count():
    from eval_harness.stats import standard_error

    # stdev of [1, 2, 3, 4] is about 1.291; divided by sqrt(4) = 2.
    assert standard_error([1.0, 2.0, 3.0, 4.0]) == pytest.approx(0.6455, abs=1e-3)
    assert standard_error([5.0]) == pytest.approx(0.0)
    assert standard_error([2.0, 2.0, 2.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        standard_error([])


def test_value_range_spread():
    from eval_harness.stats import value_range

    assert value_range([1.0, 4.0, 2.0]) == 3.0
    assert value_range([-2.0, 2.0]) == 4.0
    assert value_range([5.0]) == 0.0
    assert value_range([3.0, 3.0, 3.0]) == 0.0
    with pytest.raises(ValueError):
        value_range([])


def test_sample_variance_bessel_corrected():
    from eval_harness.stats import sample_variance

    # Variance of [1, 2, 3, 4] with denominator n - 1 is 5/3.
    assert sample_variance([1.0, 2.0, 3.0, 4.0]) == pytest.approx(5.0 / 3.0)
    assert sample_variance([5.0]) == pytest.approx(0.0)
    assert sample_variance([2.0, 2.0, 2.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        sample_variance([])


def test_population_variance_uses_n_denominator():
    from eval_harness.stats import population_variance

    # Population variance of [1, 2, 3, 4] with denominator n is 1.25,
    # smaller than the sample variance (5/3) of the same values.
    assert population_variance([1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.25)
    assert population_variance([5.0]) == pytest.approx(0.0)
    assert population_variance([2.0, 2.0, 2.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        population_variance([])


def test_root_mean_square_weights_large_values():
    from eval_harness.stats import root_mean_square

    # sqrt((9 + 16) / 2) = sqrt(12.5); RMS sits above the plain mean of 3.5.
    assert root_mean_square([3.0, 4.0]) == pytest.approx(12.5 ** 0.5)
    assert root_mean_square([3.0, 4.0]) > 3.5
    assert root_mean_square([-5.0]) == pytest.approx(5.0)
    assert root_mean_square([0.0, 0.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        root_mean_square([])


def test_geometric_mean_for_ratio_scores():
    from eval_harness.stats import geometric_mean

    assert geometric_mean([1.0, 4.0]) == pytest.approx(2.0)
    assert geometric_mean([2.0, 8.0, 32.0]) == pytest.approx(8.0)
    assert geometric_mean([5.0]) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        geometric_mean([])
    with pytest.raises(ValueError):
        geometric_mean([1.0, 0.0])
    with pytest.raises(ValueError):
        geometric_mean([1.0, -2.0])


def test_harmonic_mean_for_rates():
    from eval_harness.stats import harmonic_mean

    # Harmonic mean of 1 and 4 is 2 / (1 + 1/4) = 1.6, below the arithmetic mean.
    assert harmonic_mean([1.0, 4.0]) == pytest.approx(1.6)
    assert harmonic_mean([2.0, 2.0, 2.0]) == pytest.approx(2.0)
    assert harmonic_mean([5.0]) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        harmonic_mean([])
    with pytest.raises(ValueError):
        harmonic_mean([1.0, 0.0])


def test_midrange_averages_the_extremes():
    from eval_harness.stats import midrange

    assert midrange([1.0, 4.0]) == pytest.approx(2.5)
    assert midrange([2.0, 2.0, 2.0]) == pytest.approx(2.0)
    assert midrange([5.0]) == pytest.approx(5.0)
    assert midrange([-3.0, 7.0, 1.0]) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        midrange([])


def test_z_scores_measure_distance_from_mean():
    from eval_harness.stats import z_scores

    scores = z_scores([1.0, 2.0, 3.0])
    assert scores == pytest.approx([-1.0, 0.0, 1.0])
    # Z-scores of any non-constant list sum to zero.
    assert sum(z_scores([0.2, 0.5, 0.9, 0.4])) == pytest.approx(0.0)
    assert z_scores([5.0]) == [0.0]
    assert z_scores([2.0, 2.0, 2.0]) == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        z_scores([])


def test_mean_absolute_deviation_measures_spread_around_mean():
    from eval_harness.stats import mean_absolute_deviation

    assert mean_absolute_deviation([1.0, 2.0, 3.0]) == pytest.approx(2 / 3)
    assert mean_absolute_deviation([5.0]) == pytest.approx(0.0)
    assert mean_absolute_deviation([2.0, 2.0, 2.0]) == pytest.approx(0.0)
    assert mean_absolute_deviation([0.0, 10.0]) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        mean_absolute_deviation([])


def test_interpercentile_range_ignores_extreme_runs():
    from eval_harness.stats import interpercentile_range

    values = [float(i) for i in range(101)]
    assert interpercentile_range(values) == pytest.approx(80.0)
    assert interpercentile_range(values, 25.0, 75.0) == pytest.approx(50.0)
    assert interpercentile_range([3.0, 3.0, 3.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        interpercentile_range(values, 90.0, 10.0)
    with pytest.raises(ValueError):
        interpercentile_range([])


def test_skewness_detects_tail_direction():
    from eval_harness.stats import skewness

    assert skewness([1.0, 2.0, 3.0]) == pytest.approx(0.0)
    # A single high outlier pulls the right tail out.
    assert skewness([1.0, 2.0, 3.0, 4.0, 10.0]) > 0.0
    assert skewness([10.0, 9.0, 8.0, 7.0, 1.0]) < 0.0
    assert skewness([5.0]) == pytest.approx(0.0)
    assert skewness([2.0, 2.0, 2.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        skewness([])


def test_kurtosis_flags_heavy_tails():
    from eval_harness.stats import kurtosis

    # One far outlier among tight values: much heavier tails than normal.
    assert kurtosis([1.0, 1.0, 1.0, 1.0, 10.0]) > 0.0
    # Evenly spread values have thinner tails than a normal distribution.
    assert kurtosis([1.0, 2.0, 3.0, 4.0, 5.0]) < 0.0
    assert kurtosis([5.0]) == pytest.approx(0.0)
    assert kurtosis([2.0, 2.0, 2.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        kurtosis([])


def test_winsorized_mean_clamps_extreme_runs():
    from eval_harness.stats import winsorized_mean

    # 20th percentile of [0, 1, 2, 3, 100] is 0.8 and the 80th is 22.4,
    # so the clamped list is [0.8, 1, 2, 3, 22.4] with mean 5.84.
    assert winsorized_mean([0.0, 1.0, 2.0, 3.0, 100.0], 0.2) == pytest.approx(5.84)
    # At proportion 0 nothing is clamped, so this is the plain mean.
    assert winsorized_mean([1.0, 2.0, 3.0], 0.0) == pytest.approx(2.0)
    assert winsorized_mean([5.0]) == pytest.approx(5.0)
    assert winsorized_mean([2.0, 2.0, 2.0]) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        winsorized_mean([])
    with pytest.raises(ValueError):
        winsorized_mean([1.0, 2.0], 0.5)


def test_outlier_count_flags_values_outside_tukey_fences():
    from eval_harness.stats import outlier_count

    # Q1 2.25, Q3 4.75, IQR 2.5, so the fences are -1.5 and 8.5:
    # only the 100 is outside.
    assert outlier_count([1.0, 2.0, 3.0, 4.0, 5.0, 100.0]) == 1
    assert outlier_count([1.0, 2.0, 3.0, 4.0, 5.0]) == 0
    # A wider fence admits the same point.
    assert outlier_count([1.0, 2.0, 3.0, 4.0, 5.0, 100.0], k=50.0) == 0
    assert outlier_count([5.0]) == 0
    assert outlier_count([2.0, 2.0, 2.0]) == 0
    with pytest.raises(ValueError):
        outlier_count([])
    with pytest.raises(ValueError):
        outlier_count([1.0, 2.0], k=0.0)


def test_outlier_values_returns_flagged_values_in_input_order():
    from eval_harness.stats import outlier_count, outlier_values

    # Same fences as the outlier_count test: -1.5 and 8.5.
    assert outlier_values([1.0, 2.0, 3.0, 4.0, 5.0, 100.0]) == [100.0]
    assert outlier_values([1.0, 2.0, 3.0, 4.0, 5.0]) == []
    # Low and high outliers both come back, in the order they appeared.
    vals = [-50.0, 1.0, 2.0, 3.0, 4.0, 5.0, 100.0]
    assert outlier_values(vals) == [-50.0, 100.0]
    assert len(outlier_values(vals)) == outlier_count(vals)
    assert outlier_values([1.0, 2.0, 3.0, 4.0, 5.0, 100.0], k=50.0) == []
    with pytest.raises(ValueError):
        outlier_values([])
    with pytest.raises(ValueError):
        outlier_values([1.0, 2.0], k=0.0)


def test_outlier_share_is_the_flagged_fraction():
    from eval_harness.stats import outlier_count, outlier_share

    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 100.0]
    assert outlier_share(vals) == pytest.approx(outlier_count(vals) / len(vals))
    assert outlier_share(vals) == pytest.approx(1 / 6)
    assert outlier_share([1.0, 2.0, 3.0, 4.0, 5.0]) == pytest.approx(0.0)
    assert outlier_share(vals, k=50.0) == pytest.approx(0.0)
    assert outlier_share([5.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        outlier_share([])
    with pytest.raises(ValueError):
        outlier_share([1.0, 2.0], k=0.0)


def test_percentile_rank_is_the_share_at_or_below_a_score():
    from eval_harness.stats import percentile_rank

    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile_rank(vals, 0.5) == pytest.approx(0.0)
    assert percentile_rank(vals, 3.0) == pytest.approx(0.6)
    assert percentile_rank(vals, 5.0) == pytest.approx(1.0)
    assert percentile_rank(vals, 100.0) == pytest.approx(1.0)
    assert percentile_rank([5.0], 5.0) == pytest.approx(1.0)
    assert percentile_rank([5.0], 4.0) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        percentile_rank([], 1.0)


def test_share_within_is_the_fraction_inside_the_band():
    from eval_harness.stats import share_within

    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert share_within(vals, 2.0, 4.0) == pytest.approx(0.6)
    assert share_within(vals, 0.0, 10.0) == pytest.approx(1.0)
    assert share_within(vals, 6.0, 9.0) == pytest.approx(0.0)
    assert share_within(vals, 3.0, 3.0) == pytest.approx(0.2)
    assert share_within([5.0], 5.0, 5.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        share_within([], 0.0, 1.0)
    with pytest.raises(ValueError):
        share_within(vals, 4.0, 2.0)


def test_share_above_counts_strictly_greater_values():
    from eval_harness.stats import share_above
    assert share_above([1.0, 2.0, 3.0, 4.0], 2.0) == 0.5
    assert share_above([1.0, 2.0], 5.0) == 0.0
    assert share_above([], 1.0) == 0.0


def test_share_below_counts_strictly_smaller_values():
    from eval_harness.stats import share_below
    assert share_below([1.0, 2.0, 3.0, 4.0], 3.0) == 0.5
    assert share_below([1.0, 2.0], 0.5) == 0.0
    assert share_below([], 1.0) == 0.0


def test_count_within_counts_values_inside_the_band():
    from eval_harness.stats import count_within

    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert count_within(vals, 2.0, 4.0) == 3
    assert count_within(vals, 0.0, 10.0) == 5
    assert count_within(vals, 6.0, 9.0) == 0
    assert count_within(vals, 3.0, 3.0) == 1
    assert count_within([5.0], 5.0, 5.0) == 1
    with pytest.raises(ValueError):
        count_within([], 0.0, 1.0)
    with pytest.raises(ValueError):
        count_within(vals, 4.0, 2.0)


def test_count_below_counts_strictly_smaller_values():
    from eval_harness.stats import count_below
    assert count_below([1.0, 2.0, 3.0, 4.0], 3.0) == 2
    assert count_below([1.0, 2.0], 0.5) == 0
    assert count_below([], 1.0) == 0
    assert count_below([2.0, 2.0], 2.0) == 0


def test_count_above_counts_strictly_greater_values():
    from eval_harness.stats import count_above
    assert count_above([1.0, 2.0, 3.0, 4.0], 2.0) == 2
    assert count_above([1.0, 2.0], 5.0) == 0
    assert count_above([], 1.0) == 0
    assert count_above([2.0, 2.0], 2.0) == 0

def test_count_at_least_counts_equal_values():
    from eval_harness.stats import count_at_least
    assert count_at_least([1.0, 2.0, 3.0, 4.0], 2.0) == 3
    assert count_at_least([1.0, 2.0], 5.0) == 0
    assert count_at_least([], 1.0) == 0
    assert count_at_least([2.0, 2.0], 2.0) == 2


def test_count_at_most_counts_equal_values():
    from eval_harness.stats import count_at_most
    assert count_at_most([1.0, 2.0, 3.0, 4.0], 3.0) == 3
    assert count_at_most([1.0, 2.0], 0.5) == 0
    assert count_at_most([], 1.0) == 0
    assert count_at_most([2.0, 2.0], 2.0) == 2


def test_count_outside_counts_values_outside_the_band():
    from eval_harness.stats import count_outside

    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert count_outside(vals, 2.0, 4.0) == 2
    assert count_outside(vals, 0.0, 10.0) == 0
    assert count_outside(vals, 6.0, 9.0) == 5
    assert count_outside(vals, 3.0, 3.0) == 4
    with pytest.raises(ValueError):
        count_outside([], 0.0, 1.0)
    with pytest.raises(ValueError):
        count_outside(vals, 4.0, 2.0)


def test_share_outside_counts_fraction_outside_the_band():
    from eval_harness.stats import share_outside

    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert share_outside(vals, 2.0, 4.0) == 0.4
    assert share_outside(vals, 0.0, 10.0) == 0.0
    assert share_outside(vals, 6.0, 9.0) == 1.0
    assert share_outside([], 0.0, 1.0) == 0.0
    with pytest.raises(ValueError):
        share_outside(vals, 4.0, 2.0)


def test_share_at_least_counts_fraction_meeting_the_bar():
    from eval_harness.stats import share_at_least

    vals = [1.0, 2.0, 3.0, 4.0]
    assert share_at_least(vals, 3.0) == 0.5
    assert share_at_least(vals, 1.0) == 1.0
    assert share_at_least(vals, 5.0) == 0.0
    assert share_at_least([], 1.0) == 0.0
    assert share_at_least([2.0, 2.0], 2.0) == 1.0


def test_share_at_most_counts_fraction_under_the_ceiling():
    from eval_harness.stats import share_at_most

    vals = [1.0, 2.0, 3.0, 4.0]
    assert share_at_most(vals, 2.0) == 0.5
    assert share_at_most(vals, 4.0) == 1.0
    assert share_at_most(vals, 0.0) == 0.0
    assert share_at_most([], 1.0) == 0.0
    assert share_at_most([2.0, 2.0], 2.0) == 1.0

def test_count_distinct_counts_unique_values():
    from eval_harness.stats import count_distinct

    assert count_distinct([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 3
    assert count_distinct([1.0, 2.0, 3.0]) == 3
    assert count_distinct([2.0, 2.0]) == 1
    assert count_distinct([]) == 0


def test_share_distinct_measures_uniqueness():
    from eval_harness.stats import share_distinct

    assert share_distinct([1.0, 2.0, 3.0]) == 1.0
    assert share_distinct([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 0.5
    assert share_distinct([2.0, 2.0]) == 0.5
    assert share_distinct([]) == 0.0


def test_count_duplicates_counts_repeats_past_the_first():
    from eval_harness.stats import count_duplicates

    assert count_duplicates([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 3
    assert count_duplicates([1.0, 2.0, 3.0]) == 0
    assert count_duplicates([2.0, 2.0]) == 1
    assert count_duplicates([]) == 0


def test_share_duplicates_measures_repeat_fraction():
    from eval_harness.stats import share_duplicates

    assert share_duplicates([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 0.5
    assert share_duplicates([1.0, 2.0, 3.0]) == 0.0
    assert share_duplicates([2.0, 2.0]) == 0.5
    assert share_duplicates([]) == 0.0


def test_count_singletons_counts_one_off_values():
    from eval_harness.stats import count_singletons

    assert count_singletons([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 1
    assert count_singletons([1.0, 2.0, 3.0]) == 3
    assert count_singletons([2.0, 2.0]) == 0
    assert count_singletons([]) == 0


def test_share_singletons_measures_one_off_fraction():
    from eval_harness.stats import share_singletons

    assert share_singletons([1.0, 2.0, 3.0]) == 1.0
    assert share_singletons([2.0, 2.0]) == 0.0
    assert share_singletons([]) == 0.0
    assert abs(share_singletons([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) - (1 / 6)) < 1e-9


def test_count_repeated_values_counts_distinct_repeats():
    from eval_harness.stats import count_repeated_values

    assert count_repeated_values([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 2
    assert count_repeated_values([1.0, 2.0, 3.0]) == 0
    assert count_repeated_values([2.0, 2.0]) == 1
    assert count_repeated_values([]) == 0


def test_share_repeated_values_measures_distinct_repeat_share():
    from eval_harness.stats import share_repeated_values

    assert share_repeated_values([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 2 / 3
    assert share_repeated_values([1.0, 2.0, 3.0]) == 0.0
    assert share_repeated_values([2.0, 2.0]) == 1.0
    assert share_repeated_values([]) == 0.0


def test_most_common_value_picks_the_mode():
    from eval_harness.stats import most_common_value

    assert most_common_value([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 3.0
    assert most_common_value([1.0, 2.0, 3.0]) == 1.0
    assert most_common_value([2.0, 2.0]) == 2.0
    assert most_common_value([]) is None


def test_frequency_of_counts_one_score():
    from eval_harness.stats import frequency_of

    assert frequency_of([3.0, 1.0, 2.0, 2.0, 3.0], 2.0) == 2
    assert frequency_of([3.0, 1.0, 2.0, 2.0, 3.0], 3.0) == 2
    assert frequency_of([3.0, 1.0], 9.0) == 0
    assert frequency_of([], 1.0) == 0

def test_least_common_value_picks_the_rarest():
    from eval_harness.stats import least_common_value

    assert least_common_value([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 1.0
    assert least_common_value([1.0, 2.0, 3.0]) == 1.0
    assert least_common_value([2.0, 2.0]) == 2.0
    assert least_common_value([]) is None

def test_mode_frequency_counts_the_mode():
    from eval_harness.stats import mode_frequency

    assert mode_frequency([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 3
    assert mode_frequency([1.0, 2.0, 3.0]) == 1
    assert mode_frequency([2.0, 2.0]) == 2
    assert mode_frequency([]) == 0


def test_mode_share_measures_mode_dominance():
    from eval_harness.stats import mode_share

    assert mode_share([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 0.5
    assert mode_share([1.0, 2.0, 3.0]) == 1 / 3
    assert mode_share([2.0, 2.0]) == 1.0
    assert mode_share([]) == 0.0


def test_least_common_frequency_counts_the_rarest():
    from eval_harness.stats import least_common_frequency

    assert least_common_frequency([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 1
    assert least_common_frequency([1.0, 2.0, 3.0]) == 1
    assert least_common_frequency([2.0, 2.0]) == 2
    assert least_common_frequency([]) == 0


def test_least_common_share_measures_rarity():
    from eval_harness.stats import least_common_share

    assert least_common_share([1.0, 2.0, 2.0, 3.0, 3.0, 3.0]) == 1 / 6
    assert least_common_share([1.0, 2.0, 3.0]) == 1 / 3
    assert least_common_share([2.0, 2.0]) == 1.0
    assert least_common_share([]) == 0.0


def test_distinct_values_lists_sorted_unique_scores():
    from eval_harness.stats import distinct_values

    assert distinct_values([3.0, 1.0, 2.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]
    assert distinct_values([2.0, 2.0]) == [2.0]
    assert distinct_values([1.0]) == [1.0]
    assert distinct_values([]) == []


def test_duplicate_values_lists_repeated_scores():
    from eval_harness.stats import duplicate_values

    assert duplicate_values([3.0, 1.0, 2.0, 2.0, 3.0]) == [2.0, 3.0]
    assert duplicate_values([1.0, 2.0, 3.0]) == []
    assert duplicate_values([2.0, 2.0]) == [2.0]
    assert duplicate_values([]) == []


def test_singleton_values_lists_one_off_scores():
    from eval_harness.stats import singleton_values

    assert singleton_values([3.0, 1.0, 2.0, 2.0, 3.0]) == [1.0]
    assert singleton_values([1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]
    assert singleton_values([2.0, 2.0]) == []
    assert singleton_values([]) == []



def test_repeated_values_lists_scores_seen_at_least_twice():
    from eval_harness.stats import repeated_values

    assert repeated_values([3.0, 1.0, 2.0, 2.0, 3.0]) == [2.0, 3.0]
    assert repeated_values([1.0, 2.0, 3.0]) == []
    assert repeated_values([2.0, 2.0, 2.0]) == [2.0]
    assert repeated_values([]) == []


def test_value_frequencies_counts_each_distinct_score():
    from eval_harness.stats import value_frequencies

    assert value_frequencies([3.0, 1.0, 2.0, 2.0, 3.0]) == {1.0: 1, 2.0: 2, 3.0: 2}
    assert value_frequencies([1.0, 2.0, 3.0]) == {1.0: 1, 2.0: 1, 3.0: 1}
    assert value_frequencies([2.0, 2.0, 2.0]) == {2.0: 3}
    assert value_frequencies([]) == {}


def test_value_shares_shares_each_distinct_score():
    from eval_harness.stats import value_shares

    assert value_shares([3.0, 1.0, 2.0, 2.0, 3.0]) == {1.0: 0.2, 2.0: 0.4, 3.0: 0.4}
    assert value_shares([1.0, 2.0, 3.0]) == {1.0: 1 / 3, 2.0: 1 / 3, 3.0: 1 / 3}
    assert value_shares([2.0, 2.0, 2.0]) == {2.0: 1.0}
    assert value_shares([]) == {}


def test_values_by_frequency_ranks_scores_by_count():
    from eval_harness.stats import values_by_frequency

    assert values_by_frequency([3.0, 1.0, 2.0, 2.0, 3.0]) == [2.0, 3.0, 1.0]
    assert values_by_frequency([1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]
    assert values_by_frequency([2.0, 2.0, 2.0]) == [2.0]
    assert values_by_frequency([]) == []


def test_values_by_share_ranks_scores_by_share():
    from eval_harness.stats import values_by_share

    assert values_by_share([3.0, 1.0, 2.0, 2.0, 3.0]) == [2.0, 3.0, 1.0]
    assert values_by_share([1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]
    assert values_by_share([2.0, 2.0, 2.0]) == [2.0]
    assert values_by_share([]) == []


def test_values_by_rarity_ranks_scores_rarest_first():
    from eval_harness.stats import values_by_rarity

    assert values_by_rarity([3.0, 1.0, 2.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]
    assert values_by_rarity([1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]
    assert values_by_rarity([2.0, 2.0, 2.0]) == [2.0]
    assert values_by_rarity([]) == []


def test_frequency_range_measures_frequency_gap():
    from eval_harness.stats import frequency_range

    assert frequency_range([3.0, 1.0, 2.0, 2.0, 3.0, 3.0]) == 2
    assert frequency_range([1.0, 2.0, 3.0]) == 0
    assert frequency_range([2.0, 2.0, 2.0]) == 0
    assert frequency_range([]) == 0

def test_share_range_measures_share_gap():
    from eval_harness.stats import share_range

    assert share_range([3.0, 1.0, 2.0, 2.0, 3.0, 3.0]) == 0.5 - 1 / 6
    assert share_range([1.0, 2.0, 3.0]) == 0.0
    assert share_range([2.0, 2.0, 2.0]) == 0.0
    assert share_range([]) == 0.0



def test_rarest_value_picks_least_frequent_score():
    from eval_harness.stats import rarest_value

    assert rarest_value([3.0, 1.0, 2.0, 2.0, 3.0]) == 1.0
    assert rarest_value([1.0, 2.0, 3.0]) == 1.0
    assert rarest_value([2.0, 2.0, 2.0]) == 2.0
    assert rarest_value([]) is None


def test_most_common_value_picks_most_frequent_score():
    from eval_harness.stats import most_common_value

    assert most_common_value([3.0, 1.0, 2.0, 2.0, 3.0]) == 2.0
    assert most_common_value([1.0, 2.0, 3.0]) == 1.0
    assert most_common_value([2.0, 2.0, 2.0]) == 2.0
    assert most_common_value([]) is None


def test_median_frequency_typical_distinct_count():
    from eval_harness.stats import median_frequency

    assert median_frequency([3.0, 1.0, 2.0, 2.0, 3.0, 3.0]) == 2.0
    assert median_frequency([1.0, 2.0, 3.0]) == 1.0
    assert median_frequency([2.0, 2.0, 2.0]) == 3.0
    assert median_frequency([1.0, 2.0, 2.0, 2.0]) == 2.0
    assert median_frequency([]) == 0.0


def test_mean_frequency_averages_distinct_counts():
    from eval_harness.stats import mean_frequency

    assert mean_frequency([3.0, 1.0, 2.0, 2.0, 3.0, 3.0]) == 2.0
    assert mean_frequency([1.0, 2.0, 3.0]) == 1.0
    assert mean_frequency([2.0, 2.0, 2.0]) == 3.0
    assert mean_frequency([]) == 0.0


def test_share_of_weighs_one_score():
    from eval_harness.stats import share_of

    assert share_of([3.0, 1.0, 2.0, 2.0], 2.0) == 0.5
    assert share_of([3.0, 1.0, 2.0, 2.0], 3.0) == 0.25
    assert share_of([3.0, 1.0], 9.0) == 0.0
    assert share_of([], 1.0) == 0.0


def test_frequency_variance_measures_count_spread():
    from eval_harness.stats import frequency_variance

    assert frequency_variance([3.0, 1.0, 2.0, 2.0, 3.0, 3.0]) == 0.0
    assert frequency_variance([1.0, 2.0, 3.0]) == 0.0
    assert frequency_variance([2.0, 2.0, 2.0]) == 0.0
    assert frequency_variance([1.0, 1.0, 2.0]) == 0.25
    assert frequency_variance([]) == 0.0


def test_frequency_stddev_measures_count_spread_in_count_units():
    from eval_harness.stats import frequency_stddev

    assert frequency_stddev([3.0, 1.0, 2.0, 2.0, 3.0, 3.0]) == 0.0
    assert frequency_stddev([1.0, 1.0, 2.0]) == 0.5
    assert frequency_stddev([]) == 0.0


def test_frequency_coefficient_of_variation_scales_spread_by_mean():
    from eval_harness.stats import frequency_coefficient_of_variation

    assert frequency_coefficient_of_variation([1.0, 1.0, 2.0]) == 0.5 / 1.5
    assert frequency_coefficient_of_variation([2.0, 2.0, 2.0]) == 0.0
    assert frequency_coefficient_of_variation([1.0, 2.0, 3.0]) == 0.0
    assert frequency_coefficient_of_variation([]) == 0.0


def test_frequency_mean_absolute_deviation_measures_typical_count_gap():
    from eval_harness.stats import frequency_mean_absolute_deviation

    assert frequency_mean_absolute_deviation([1.0, 1.0, 2.0]) == 0.5
    assert frequency_mean_absolute_deviation([2.0, 2.0, 2.0]) == 0.0
    assert frequency_mean_absolute_deviation([1.0, 2.0, 3.0]) == 0.0
    assert frequency_mean_absolute_deviation([]) == 0.0


def test_frequency_median_absolute_deviation_measures_typical_gap_steadily():
    from eval_harness.stats import frequency_median_absolute_deviation

    # frequencies are 2 and 1; median 1.5; gaps 0.5 and 0.5
    assert frequency_median_absolute_deviation([1.0, 1.0, 2.0]) == 0.5
    assert frequency_median_absolute_deviation([2.0, 2.0, 2.0]) == 0.0
    assert frequency_median_absolute_deviation([1.0, 2.0, 3.0]) == 0.0
    assert frequency_median_absolute_deviation([]) == 0.0


def test_frequency_interquartile_range_measures_middle_spread():
    from eval_harness.stats import frequency_interquartile_range

    # frequencies are 2 and 1; quartiles 1.25 and 1.75
    assert frequency_interquartile_range([1.0, 1.0, 2.0]) == 0.5
    assert frequency_interquartile_range([2.0, 2.0, 2.0]) == 0.0
    assert frequency_interquartile_range([1.0, 2.0, 3.0]) == 0.0
    assert frequency_interquartile_range([1.0]) == 0.0
    assert frequency_interquartile_range([]) == 0.0


def test_frequency_quartile_coefficient_scales_middle_spread():
    from eval_harness.stats import frequency_quartile_coefficient

    # frequencies are 2 and 1; quartiles 1.25 and 1.75; (0.5)/(3.0)
    assert frequency_quartile_coefficient([1.0, 1.0, 2.0]) == 0.5 / 3.0
    assert frequency_quartile_coefficient([2.0, 2.0, 2.0]) == 0.0
    assert frequency_quartile_coefficient([1.0]) == 0.0
    assert frequency_quartile_coefficient([]) == 0.0


def test_frequency_midhinge_averages_the_quartiles():
    from eval_harness.stats import frequency_midhinge

    # frequencies are 2 and 1; quartiles 1.25 and 1.75; mean 1.5
    assert frequency_midhinge([1.0, 1.0, 2.0]) == 1.5
    assert frequency_midhinge([2.0, 2.0, 2.0]) == 1.0
    assert frequency_midhinge([1.0]) == 0.0
    assert frequency_midhinge([]) == 0.0


def test_frequency_trimean_weights_the_median():
    from eval_harness.stats import frequency_trimean

    # frequencies are 2 and 1; quartiles 1.25 and 1.75, median 1.5
    assert frequency_trimean([1.0, 1.0, 2.0]) == 1.5
    assert frequency_trimean([1.0, 2.0, 3.0]) == 1.0
    assert frequency_trimean([2.0, 2.0, 2.0]) == 0.0
    assert frequency_trimean([1.0]) == 0.0
    assert frequency_trimean([]) == 0.0


def test_frequency_quartile_skewness_reads_asymmetry():
    from eval_harness.stats import frequency_quartile_skewness

    # frequencies 4, 1, 1: quartiles 1.0 and 2.5, median 1.0
    assert frequency_quartile_skewness([1.0, 1.0, 1.0, 1.0, 2.0, 3.0]) == 1.0
    # symmetric frequencies give no skew
    assert frequency_quartile_skewness([1.0, 1.0, 2.0]) == 0.0
    assert frequency_quartile_skewness([2.0, 2.0, 2.0]) == 0.0
    assert frequency_quartile_skewness([1.0]) == 0.0
    assert frequency_quartile_skewness([]) == 0.0


def test_frequency_quartile_deviation_halves_the_spread():
    from eval_harness.stats import frequency_quartile_deviation

    # frequencies are 2 and 1; quartiles 1.25 and 1.75; half spread 0.25
    assert frequency_quartile_deviation([1.0, 1.0, 2.0]) == 0.25
    # frequencies 4, 1, 1: quartiles 1.0 and 2.5; half spread 0.75
    assert frequency_quartile_deviation([1.0, 1.0, 1.0, 1.0, 2.0, 3.0]) == 0.75
    assert frequency_quartile_deviation([2.0, 2.0, 2.0]) == 0.0
    assert frequency_quartile_deviation([1.0]) == 0.0
    assert frequency_quartile_deviation([]) == 0.0


def test_frequency_entropy_reads_spread():
    from eval_harness.stats import frequency_entropy

    # shares 2/3 and 1/3 give about 0.918 bits
    assert frequency_entropy([1.0, 1.0, 2.0]) == -(2 / 3) * __import__("math").log2(2 / 3) - (1 / 3) * __import__("math").log2(1 / 3)
    # evenly repeated values give one bit
    assert frequency_entropy([1.0, 2.0]) == 1.0
    assert frequency_entropy([2.0, 2.0, 2.0]) == 0.0
    assert frequency_entropy([1.0]) == 0.0
    assert frequency_entropy([]) == 0.0


def test_normalized_frequency_entropy_scales_to_one():
    from eval_harness.stats import normalized_frequency_entropy

    # evenly repeated values are as spread as they can be
    assert normalized_frequency_entropy([1.0, 2.0]) == 1.0
    assert normalized_frequency_entropy([1.0, 2.0, 3.0]) == 1.0
    # shares 2/3 and 1/3 already have two distinct values, so scale is 1
    assert normalized_frequency_entropy([1.0, 1.0, 2.0]) == -(2 / 3) * __import__("math").log2(2 / 3) - (1 / 3) * __import__("math").log2(1 / 3)
    assert normalized_frequency_entropy([2.0, 2.0, 2.0]) == 0.0
    assert normalized_frequency_entropy([1.0]) == 0.0
    assert normalized_frequency_entropy([]) == 0.0


def test_frequency_interquartile_mean_averages_middle_half():
    from eval_harness.stats import frequency_interquartile_mean

    # frequencies 4, 1, 1: quartiles 1.0 and 2.5; only the 1s are in range
    assert frequency_interquartile_mean([1.0, 1.0, 1.0, 1.0, 2.0, 3.0]) == 1.0
    # frequencies 3, 2, 1: quartiles 1.5 and 2.5; only the 2 is in range
    assert frequency_interquartile_mean([1.0, 1.0, 1.0, 2.0, 2.0, 3.0]) == 2.0
    assert frequency_interquartile_mean([2.0, 2.0, 2.0]) == 0.0
    assert frequency_interquartile_mean([1.0]) == 0.0
    assert frequency_interquartile_mean([]) == 0.0


def test_frequency_geometric_mean_dampens_a_dominant_value():
    from eval_harness.stats import frequency_geometric_mean

    # frequencies 2, 1, 1: geometric mean is the cube root of 2
    assert frequency_geometric_mean([1.0, 1.0, 2.0, 3.0]) == 2.0 ** (1.0 / 3.0)
    # evenly repeated values keep their shared frequency
    assert frequency_geometric_mean([1.0, 1.0, 2.0, 2.0]) == 2.0
    assert frequency_geometric_mean([2.0, 2.0, 2.0]) == 0.0
    assert frequency_geometric_mean([1.0]) == 0.0
    assert frequency_geometric_mean([]) == 0.0


def test_frequency_harmonic_mean_penalises_singletons():
    from eval_harness.stats import frequency_harmonic_mean

    # frequencies 2, 1, 1: harmonic mean is 3 / (1/2 + 1 + 1) = 1.2
    assert frequency_harmonic_mean([1.0, 1.0, 2.0, 3.0]) == 1.2
    # evenly repeated values keep their shared frequency
    assert frequency_harmonic_mean([1.0, 1.0, 2.0, 2.0]) == 2.0
    assert frequency_harmonic_mean([2.0, 2.0, 2.0]) == 0.0
    assert frequency_harmonic_mean([1.0]) == 0.0
    assert frequency_harmonic_mean([]) == 0.0


def test_frequency_mode_finds_the_clustered_repeat_count():
    from eval_harness.stats import frequency_mode

    # frequencies 2, 1, 1: the cluster sits on appearing once
    assert frequency_mode([1.0, 1.0, 2.0, 3.0]) == 1.0
    # frequencies 3, 3, 1: the cluster sits on appearing three times
    assert frequency_mode([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0]) == 3.0
    assert frequency_mode([2.0, 2.0, 2.0]) == 0.0
    assert frequency_mode([1.0]) == 0.0
    assert frequency_mode([]) == 0.0



def test_frequency_minimum_finds_the_sparsest_repeat_count():
    from eval_harness.stats import frequency_minimum

    # frequencies 2, 1, 1: the floor is appearing once
    assert frequency_minimum([1.0, 1.0, 2.0, 3.0]) == 1.0
    # frequencies 3, 2: the floor is appearing twice
    assert frequency_minimum([1.0, 1.0, 1.0, 2.0, 2.0]) == 2.0
    assert frequency_minimum([2.0, 2.0, 2.0]) == 0.0
    assert frequency_minimum([1.0]) == 0.0
    assert frequency_minimum([]) == 0.0


def test_frequency_maximum_finds_the_dominant_repeat_count():
    from eval_harness.stats import frequency_maximum

    # frequencies 2, 1, 1: the ceiling is appearing twice
    assert frequency_maximum([1.0, 1.0, 2.0, 3.0]) == 2.0
    # frequencies 3, 2: the ceiling is appearing three times
    assert frequency_maximum([1.0, 1.0, 1.0, 2.0, 2.0]) == 3.0
    assert frequency_maximum([2.0, 2.0, 2.0]) == 0.0
    assert frequency_maximum([1.0]) == 0.0
    assert frequency_maximum([]) == 0.0

def test_frequency_midrange_sits_between_floor_and_ceiling():
    from eval_harness.stats import frequency_midrange

    # frequencies 2, 1, 1: midpoint of 1 and 2 is 1.5
    assert frequency_midrange([1.0, 1.0, 2.0, 3.0]) == 1.5
    # frequencies 3, 2: midpoint of 2 and 3 is 2.5
    assert frequency_midrange([1.0, 1.0, 1.0, 2.0, 2.0]) == 2.5
    assert frequency_midrange([2.0, 2.0, 2.0]) == 0.0
    assert frequency_midrange([1.0]) == 0.0
    assert frequency_midrange([]) == 0.0
