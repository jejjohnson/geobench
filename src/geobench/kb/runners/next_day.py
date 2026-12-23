"""The next-day scenarios on a station's record: tomorrow's highest temperature from the
last days, by a network or with an interval, and the chance of rain tomorrow."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float, Int
from scipy import stats

from geobench.kb.backends.libraries.regression import multilayer_perceptron_regression
from geobench.kb.backends.numpy import prediction, statistics
from geobench.kb.runners.held_out_years import (
    Outcome,
    feasible_plans,
    require_plan,
    score_splits,
    splits,
)
from geobench.worlds.observers.station import StationRecord


Rows = Float[np.ndarray, "day feature"]
Series = Float[np.ndarray, " day"]
Mask = Bool[np.ndarray, " day"]


def past_days(values: Float[np.ndarray, " time"], count: int) -> Rows:
    """x_t = (y_{t−count}, …, y_{t−1}), NaN where the record had not begun.

    Examples:
        >>> past_days(np.array([1.0, 2.0, 3.0]), 2).tolist()
        [[nan, nan], [nan, 1.0], [1.0, 2.0]]
    """
    columns = []
    for lag in range(count, 0, -1):
        column = np.full(values.size, np.nan)
        column[lag:] = values[:-lag]
        columns.append(column)
    return np.column_stack(columns)


def _temperature_pairs(scenario: Entry, record: StationRecord) -> tuple[Rows, Mask]:
    # the days before each day, and the days with every reading
    features = past_days(record.highest, scenario["past_days"])
    whole = np.isfinite(features).all(axis=1) & np.isfinite(record.highest)
    return features, whole


# --- an interval around tomorrow's temperature ---


def run_interval(
    knowledge_base: KnowledgeBase, scenario: Entry, record: StationRecord
) -> list[Outcome]:
    """Put an interval around a straight-line forecast, and count the days it holds.

    The line is fitted to the years before a calibration period, the interval sized on
    that period and judged on the held-out years after it. The baseline is the interval
    of a bell curve with the calibration errors' mean and spread.
    """
    require_plan(knowledge_base, scenario, ("split_conformal_interval",))
    features, whole = _temperature_pairs(scenario, record)
    expected = scenario["expected"]
    alpha = 1.0 - expected["interval"]
    low, high = expected["coverage_between"]
    outcomes = []
    for variant in scenario["variants"]:
        months = variant.get("calibrate_months", list(range(1, 13)))
        scores, baseline_scores, held, normal_held, asked = [], [], [], [], []
        for split in splits(scenario):
            start = split.first - scenario["calibration_years"]
            fitted_on = whole & (record.years < start)
            calibrate = whole & split.before(record.years) & (record.years >= start)
            calibrate &= np.isin(record.months, months)
            score_on = whole & split.held_out(record.years)

            def forecast(days: Mask, fitted_on: Mask = fitted_on) -> Series:
                return prediction.linear_prediction(
                    features[fitted_on], record.highest[fitted_on], features[days]
                )

            errors = record.highest[calibrate] - forecast(calibrate)
            predicted, truth = forecast(score_on), record.highest[score_on]
            interval = prediction.split_conformal_interval(predicted, errors, alpha)
            # ŷ + ē ± z s, the bell curve's interval
            half_width = stats.norm.ppf(1.0 - alpha / 2.0) * np.std(errors)
            centre = predicted + np.mean(errors)
            normal = (centre - half_width, centre + half_width)
            scores.append(prediction.interval_score(*interval, truth, alpha))
            baseline_scores.append(prediction.interval_score(*normal, truth, alpha))
            held.append((interval[0] <= truth) & (truth <= interval[1]))
            normal_held.append((normal[0] <= truth) & (truth <= normal[1]))
            asked.append(record.months[score_on])
        inside, month = np.concatenate(held), np.concatenate(asked)
        by_season = {
            f"coverage_{season}": float(np.mean(inside[np.isin(month, members)]))
            for season, members in scenario["seasons"].items()
        }
        by_split = [float(np.mean(part)) for part in held]
        coverage = float(np.mean(inside))
        judged = by_season.values() if variant.get("each_season") else [coverage]
        extra = {
            "coverage": coverage,
            "baseline_coverage": float(np.mean(np.concatenate(normal_held))),
            "coverage_split_min": min(by_split),
            "coverage_split_max": max(by_split),
            **by_season,
        }
        passed = all(low <= share <= high for share in judged)
        outcomes.append(
            score_splits(variant, scores, baseline_scores, passed, extra=extra)
        )
    return outcomes


# --- tomorrow's temperature by a small network ---


def run_network(
    knowledge_base: KnowledgeBase, scenario: Entry, record: StationRecord
) -> list[Outcome]:
    """Forecast each held-out day by a network and by a straight line, on squared error.

    A network's answer depends on the seed it started from, so a day's score is its mean
    over several. A variant may train both on cooler weeks alone and ask them about
    hotter ones.
    """
    require_plan(knowledge_base, scenario, ("multilayer_perceptron_regression",))
    features, whole = _temperature_pairs(scenario, record)
    warmest = np.max(features, axis=1)
    outcomes = []
    for variant in scenario["variants"]:
        limit = variant.get("train_below_c")
        scores, baseline_scores, hottest, by_seed = [], [], [], []
        for split in splits(scenario):
            train = whole & split.before(record.years)
            score_on = whole & split.held_out(record.years)
            if limit is not None:
                train &= warmest < limit
                score_on &= warmest >= limit
            # standardised with the training weeks' own mean and spread
            targets = record.highest[train]
            centre, spread = np.mean(targets), np.std(targets)
            known = (features[train] - centre) / spread
            asked = (features[score_on] - centre) / spread
            networks = centre + spread * multilayer_perceptron_regression(
                known,
                (targets - centre) / spread,
                asked,
                scenario["network"],
            )
            line = prediction.linear_prediction(known, targets, asked)
            truth = record.highest[score_on]
            by_seed.append((networks - truth) ** 2)
            scores.append(np.mean(by_seed[-1], axis=0))
            baseline_scores.append((line - truth) ** 2)
            hottest.append(truth >= np.quantile(truth, scenario["hottest_quantile"]))
        hot = np.concatenate(hottest)
        plan, baseline = np.concatenate(scores), np.concatenate(baseline_scores)
        seed_errors = np.mean(np.concatenate(by_seed, axis=1), axis=1)
        seed_skills = 1.0 - seed_errors / np.mean(baseline)
        extra = {
            "skill_seed_min": float(np.min(seed_skills)),
            "skill_seed_max": float(np.max(seed_skills)),
            "rmse": float(np.sqrt(np.mean(plan))),
            "baseline_rmse": float(np.sqrt(np.mean(baseline))),
            "hottest_rmse": float(np.sqrt(np.mean(plan[hot]))),
            "hottest_baseline_rmse": float(np.sqrt(np.mean(baseline[hot]))),
        }
        above = scenario["expected"]["skill_above"]
        outcomes.append(
            score_splits(
                variant,
                scores,
                baseline_scores,
                skill_above=above,
                margin_spreads=scenario["expected"]["margin_spreads"],
                extra=extra,
            )
        )
    return outcomes


# --- the chance of rain tomorrow ---


def _monthly_share(
    rained: Series, months: Int[np.ndarray, " day"], asked: Int[np.ndarray, " day"]
) -> Series:
    # the share of rainy days in each calendar month, read at the months asked
    shares = np.array([np.mean(rained[months == month]) for month in range(1, 13)])
    return shares[asked - 1]


def _rain_curve(
    knowledge_base: KnowledgeBase, strategy: str
) -> Callable[[Series, Series, Series], Series]:
    binding = knowledge_base["rain_chance_by_temperature_range"]["bindings"][strategy]
    if strategy == "logistic_regression":
        iterations = binding["sizes"]["I"]

        def curve(rained: Series, spread: Series, asked: Series) -> Series:
            weights = statistics.logistic_regression(rained, spread, iterations)
            return statistics.logistic_curve(weights, asked)

        return curve
    if strategy == "binned_detection_fraction":
        bins = knowledge_base[strategy]["settings"]["bins"]
        return lambda rained, spread, asked: statistics.binned_curve(
            spread, rained, bins, asked
        )
    raise KeyError(f"the rain bench has no notation of {strategy}")


def end_gaps(chance: Series, rained: Series, predictor: Series, share: float) -> float:
    """max |mean P − share of rain| over the lowest and the highest days of a predictor.

    Args:
        chance: P, the chance given for each day.
        rained: 1 where it rained.
        predictor: What the chance was read from.
        share: The share of days at each end.

    Examples:
        >>> chance, rained = np.full(4, 0.5), np.array([1.0, 0.0, 1.0, 0.0])
        >>> end_gaps(chance, rained, np.arange(4.0), 0.25)
        0.5
    """
    low = predictor <= np.quantile(predictor, share)
    high = predictor >= np.quantile(predictor, 1.0 - share)
    return max(float(abs(np.mean((chance - rained)[end]))) for end in (low, high))


def run_rain(
    knowledge_base: KnowledgeBase, scenario: Entry, record: StationRecord
) -> list[Outcome]:
    """Give each day its chance of rain from the day before's temperature range.

    Scored on the squared error of the chance (the Brier score), against how often it
    rains in that calendar month. Each variant names its strategy, one that selection
    admits. Where a curve says nothing the monthly share stands in.
    """
    admitted = {strategy for (strategy,) in feasible_plans(knowledge_base, scenario)}
    (spread,) = past_days(record.highest - record.lowest, 1).T
    # the curves are of the logarithm, so a range has to be positive
    whole = np.isfinite(record.rain) & (np.nan_to_num(spread) > 0.0)
    rained = (record.rain >= scenario["wet_day_mm"]).astype(float)
    expected = scenario["expected"]
    outcomes = []
    for variant in scenario["variants"]:
        strategy = variant["strategy"]
        if strategy not in admitted:
            raise LookupError(f"selection does not admit {strategy}")
        curve = _rain_curve(knowledge_base, strategy)
        months = variant.get("fit_months", list(range(1, 13)))
        scores, baseline_scores, chances, truths, asked = [], [], [], [], []
        for split in splits(scenario):
            train = whole & split.before(record.years)
            fitted_on = train & np.isin(record.months, months)
            score_on = whole & split.held_out(record.years)
            usual = _monthly_share(
                rained[train], record.months[train], record.months[score_on]
            )
            chance = curve(rained[fitted_on], spread[fitted_on], spread[score_on])
            chance = np.where(np.isnan(chance), usual, chance)
            truth = rained[score_on]
            scores.append((chance - truth) ** 2)
            baseline_scores.append((usual - truth) ** 2)
            chances.append(chance)
            truths.append(truth)
            asked.append(spread[score_on])
        gap = end_gaps(
            np.concatenate(chances),
            np.concatenate(truths),
            np.concatenate(asked),
            scenario["end_share"],
        )
        ends_hold = gap <= expected["end_gap_at_most"]
        passed = ends_hold or not variant.get("at_the_ends", False)
        extra = {"end_gap": gap, "rain_share": float(np.mean(np.concatenate(truths)))}
        outcomes.append(
            score_splits(
                variant,
                scores,
                baseline_scores,
                passed,
                skill_above=expected["skill_above"],
                margin_spreads=expected["margin_spreads"],
                extra=extra,
            )
        )
    return outcomes
