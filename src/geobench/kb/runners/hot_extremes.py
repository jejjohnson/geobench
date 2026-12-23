"""The extreme-heat scenarios on a station's record: how hot the hottest day of a later
year is, and how often a later year reaches a level."""

from __future__ import annotations

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Float, Int
from scipy import stats

from geobench.kb.backends.numpy import extremes, prediction
from geobench.kb.backends.numpy.costs import window_aggregate
from geobench.kb.runners.held_out_years import (
    Outcome,
    require_plan,
    score_splits,
    splits,
)
from geobench.worlds.observers.station import StationRecord


def hottest_days(
    record: StationRecord, days_at_least: int
) -> tuple[Int[np.ndarray, " year"], Float[np.ndarray, " year"]]:
    """The hottest day of each year read on enough days, with its year   [°C].

    Examples:
        >>> days = np.arange(4.0)
        >>> years = np.array([2000, 2000, 2001, 2001])
        >>> record = StationRecord(years, years, days, days, days)
        >>> [column.tolist() for column in hottest_days(record, 2)]
        [[2000, 2001], [1.0, 3.0]]
    """
    read = np.isfinite(record.highest)
    years, counts = np.unique(record.years[read], return_counts=True)
    years = years[counts >= days_at_least]
    peaks = [np.nanmax(record.highest[record.years == year]) for year in years]
    return years, np.array(peaks)


def trailing_mean(
    values: Float[np.ndarray, " year"], count: int
) -> Float[np.ndarray, " year"]:
    """ū_i = (1 / count) Σ_{j=0}^{count−1} u_{i−j}, NaN for the first years.

    Examples:
        >>> trailing_mean(np.array([1.0, 3.0, 5.0]), 2).tolist()
        [nan, 2.0, 4.0]
    """
    means = np.full(values.size, np.nan)
    means[count - 1 :] = window_aggregate(values, count)
    return means


def run_hottest_day(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    record: StationRecord,
    global_years: Int[np.ndarray, " any"],
    global_temperature: Float[np.ndarray, " any"],
) -> list[Outcome]:
    """Give each held-out year a distribution of its hottest day, and score it.

    The plan is a GEV whose location moves with the global mean temperature; the
    baseline is the GEV of the same years' L-moments, which does not move. The score is
    the CRPS, in degrees: a log score is infinite for a year hotter than the upper end a
    fitted distribution can have.
    """
    require_plan(knowledge_base, scenario, ("maximum_likelihood",))
    years, maxima = hottest_days(record, scenario["year_days_at_least"])
    smoothed = trailing_mean(global_temperature, scenario["warming_mean_years"])
    warming = smoothed[np.searchsorted(global_years, years)]
    levels = prediction.midpoint_levels(scenario["score_levels"])
    outcomes = []
    for variant in scenario["variants"]:
        scores, baseline_scores, slopes = [], [], []
        for split in splits(scenario):
            known, asked = split.before(years), split.held_out(years)
            usual = extremes.l_moments_fit(maxima[known])
            recent = known & (years >= split.first - variant.get("last_years", np.inf))
            location, scale, shape = extremes.l_moments_fit(maxima[recent])
            fitted = extremes.maximum_likelihood(
                extremes.gev_cost(maxima[recent], warming[recent]),
                np.array([location, 0.0, scale, shape]),
            )
            # μ_i = μ₀ + μ₁ u_i, one distribution for each held-out year
            centre = fitted[0] + fitted[1] * warming[asked]
            plan = np.expand_dims(centre, 1) + stats.genextreme.ppf(
                levels, -fitted[3], scale=fitted[2]
            )
            still = stats.genextreme.ppf(levels, -usual[2], usual[0], usual[1])
            baseline = np.broadcast_to(still, plan.shape)
            scores.append(prediction.quantile_crps(plan, maxima[asked]))
            baseline_scores.append(prediction.quantile_crps(baseline, maxima[asked]))
            slopes.append(fitted[1])
        extra = {
            "years": float(sum(part.size for part in scores)),
            "slope_min": float(min(slopes)),
            "slope_max": float(max(slopes)),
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


def chance_of_reaching(
    temperature: Float[np.ndarray, " time"],
    time: Float[np.ndarray, " time"],
    quantile: float,
    separation: int | None,
    levels: Float[np.ndarray, " level"],
    epochs: Float[np.ndarray, " epoch"],
    draws: int,
    rng: np.random.Generator,
) -> tuple[Float[np.ndarray, "epoch level"], int]:
    """P(year t reaches z) = 1 − exp(−1 / R_t(z)), from the peaks over a threshold.

    Algorithm:
        1. Threshold: a quantile of the days read.
        2. Peaks: the hottest day of each run of days above it, or every such day.
        3. Fit: the rate of peaks, log-linear in time, and a generalised Pareto
           distribution of the excess, by maximum likelihood, with its error drawn.
        4. Return period of each level at each time, as a mean chance over the draws.

    Args:
        temperature: Every day in order, NaN where not read   [°C].
        time: When each was, in years.
        quantile: The quantile of the threshold.
        separation: How many cooler days end a run; ``None`` counts every day.
        levels: z   [°C].
        epochs: t, the years asked about.
        draws: How many draws of the parameters.
        rng: The generator the scenario's seed made.

    Returns:
        The chances, and how many peaks the fit had.
    """
    threshold = float(np.nanquantile(temperature, quantile))
    # a day not read is not marked, so it ends a run
    marked = temperature > threshold
    peaks = np.flatnonzero(marked)
    if separation is not None:
        peaks = extremes.runs_declustering(marked, temperature, separation)
    # time counted from the middle of the days read, which frees β₀ from β₁
    watched = time[np.isfinite(temperature)]
    middle = float(np.mean(watched))
    # one day of the record, in years
    step = 1.0 / 365.25
    excess = temperature[peaks] - threshold
    watched_years = watched.size * step
    rate_cost = extremes.peak_rate_cost(time[peaks] - middle, watched - middle, step)
    size_cost = extremes.excess_cost(excess)
    rate = extremes.maximum_likelihood(
        rate_cost, np.array([np.log(peaks.size / watched_years), 0.0])
    )
    size = extremes.maximum_likelihood(size_cost, np.array([np.mean(excess), -0.1]))
    parameters = np.column_stack(
        [
            extremes.laplace_draws(rate_cost, rate, draws, rng),
            extremes.laplace_draws(size_cost, size, draws, rng),
        ]
    )
    chances = [
        np.mean(
            1.0
            - np.exp(
                -1.0
                / extremes.gpd_poisson_return_period(
                    parameters, threshold, level, epochs - middle
                )
            ),
            axis=0,
        )
        for level in levels
    ]
    return np.column_stack(chances), peaks.size


def _by_split(name: str, parts: list[np.ndarray]) -> dict[str, float]:
    return {
        f"{name}_split_{index}": float(np.mean(part))
        for index, part in enumerate(parts, start=1)
    }


def run_hot_years(
    knowledge_base: KnowledgeBase, scenario: Entry, record: StationRecord
) -> list[Outcome]:
    """Give each held-out year its chance of reaching a few levels, and score it.

    The levels are quantiles of the hottest days of the years before. The plan counts a
    hot spell once; the baseline counts every hot day. The score is the squared error of
    the chance (the Brier score), over every year and level.

    Beside it, the mean chance each gives the years it was fitted to and the share of
    those that reached the level: a fair count agrees there, whatever the climate did
    afterwards.
    """
    plan = (
        "empirical_quantile",
        "exceeds_reference",
        "runs_declustering",
        "maximum_likelihood",
        "gpd_poisson_return_period",
    )
    require_plan(knowledge_base, scenario, plan)
    years, maxima = hottest_days(record, scenario["year_days_at_least"])
    # the time of each day, in years
    _, starts, sizes = np.unique(record.years, return_index=True, return_counts=True)
    day = np.arange(record.years.size) - np.repeat(starts, sizes)
    time = record.years + (day + 0.5) / np.repeat(sizes, sizes)
    baseline = {**scenario["peaks"], "separation": None}
    outcomes = []
    for variant in scenario["variants"]:
        settings = {**scenario["peaks"], **variant.get("peaks", {})}
        rng = np.random.default_rng(scenario["seed"])
        scores, baseline_scores, counts, given, usual = [], [], [], [], []
        given_every_day = []
        fitted, fitted_every_day, fitted_reached = [], [], []
        for split in splits(scenario):
            known = split.before(record.years)
            earlier, asked = split.before(years), split.held_out(years)
            levels = np.quantile(maxima[earlier], scenario["level_quantiles"])
            # the earlier years first, then the held-out ones
            epochs = np.concatenate([years[earlier], years[asked]]) + 0.5
            seen = int(np.sum(earlier))
            reached = np.expand_dims(maxima[asked], 1) > levels

            def chance(
                choice: dict,
                known: np.ndarray = known,
                levels: np.ndarray = levels,
                epochs: np.ndarray = epochs,
                rng: np.random.Generator = rng,
            ) -> tuple[np.ndarray, int]:
                return chance_of_reaching(
                    record.highest[known],
                    time[known],
                    choice["quantile"],
                    choice["separation"],
                    levels,
                    epochs,
                    scenario["draws"],
                    rng,
                )

            planned, peaks = chance(settings)
            every_day, _ = chance(baseline)
            scores.append(np.ravel((planned[seen:] - reached) ** 2))
            baseline_scores.append(np.ravel((every_day[seen:] - reached) ** 2))
            counts.append(peaks)
            given.append(np.ravel(planned[seen:]))
            given_every_day.append(np.ravel(every_day[seen:]))
            usual.append(np.ravel(reached))
            fitted.append(np.ravel(planned[:seen]))
            fitted_every_day.append(np.ravel(every_day[:seen]))
            fitted_reached.append(np.ravel(np.expand_dims(maxima[earlier], 1) > levels))
        extra = {
            **_by_split("chance", given),
            **_by_split("chance_every_day", given_every_day),
            **_by_split("reached", usual),
            "peaks_min": float(min(counts)),
            "peaks_max": float(max(counts)),
            "mean_chance": float(np.mean(np.concatenate(given))),
            "mean_chance_every_day": float(np.mean(np.concatenate(given_every_day))),
            "share_reached": float(np.mean(np.concatenate(usual))),
            "fitted_chance": float(np.mean(np.concatenate(fitted))),
            "fitted_chance_every_day": float(np.mean(np.concatenate(fitted_every_day))),
            "fitted_share_reached": float(np.mean(np.concatenate(fitted_reached))),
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
