"""The scenarios on a network of stations: a map of the mean daytime high, the error
two ways of holding stations out claim for it, and the rain where there is no gauge."""

from __future__ import annotations

import functools
from collections.abc import Callable

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float, Int
from scipy import stats

from geobench.kb.backends.numpy import kernels, mapping, prediction, scattered
from geobench.kb.backends.numpy.search import Search
from geobench.kb.runners.held_out_years import Outcome, require_plan, score_splits
from geobench.worlds.observers.station import StationNetwork


Values = Float[np.ndarray, " station"]
Mask = Bool[np.ndarray, " station"]
Blocks = Int[np.ndarray, " station"]


def square_blocks(positions: Float[np.ndarray, "station coord"], side: float) -> Blocks:
    """Which square of the map each station stands in, numbered from zero.

    Examples:
        >>> square_blocks(np.array([[0.5, 0.5], [2.5, 0.1], [0.9, 0.2]]), 1.0).tolist()
        [0, 1, 0]
    """
    corners = np.floor(positions / side).astype(int)
    return np.unique(corners, axis=0, return_inverse=True)[1].ravel()


def _grids(network: StationNetwork, scenario: Entry) -> list[Blocks]:
    # the scenario's squares, with the grid moved by each of its shifts, since where a
    # grid starts is arbitrary
    shifts = np.array(scenario["grid_shifts_km"], dtype=float)
    side = scenario["block_km"]
    return [square_blocks(network.positions + shift, side) for shift in shifts]


def random_blocks(count: int, parts: int, rng: np.random.Generator) -> Blocks:
    """Which of ``parts`` random groups of nearly equal size each station falls in."""
    return rng.permutation(np.arange(count) % parts)


# --- the map of the mean daytime high ---


def _departures(
    network: StationNetwork, known: Mask, height_left_in: bool = False
) -> tuple[Values, Values]:
    # what the known stations' line in height gives everywhere, and what is left
    if height_left_in:
        line = np.full(network.highest.size, np.mean(network.highest[known]))
    else:
        heights = network.heights[:, None]
        line = prediction.linear_prediction(
            heights[known], network.highest[known], heights
        )
    return line, network.highest - line


def _fitted_covariance(
    positions: Float[np.ndarray, "station coord"],
    values: Values,
    settings: Entry,
    by_likelihood: bool,
) -> scattered.MaternCovariance:
    # the scenario states the search in units of the values' variance and of the largest
    # distance
    search, farthest = settings["search"], settings["largest_distance_km"]
    spread = float(np.var(values))

    def scaled(name: str, unit: float) -> Search:
        start, low, high = (unit * times for times in search[name])
        return start, low, high

    limits = {
        "variance": scaled("variance", spread),
        "length_scale": scaled("length_scale", farthest),
        "noise_variance": scaled("noise_variance", spread),
    }
    if by_likelihood:
        return scattered.likeliest_covariance(positions, values, **limits)
    variogram = scattered.empirical_variogram(
        positions, values, farthest, settings["lags"]
    )
    return scattered.fit_variogram(*variogram, **limits)


def map_highs(
    network: StationNetwork,
    held: Mask,
    variogram: Entry,
    *,
    length_scale_times: float = 1.0,
    height_left_in: bool = False,
    by_likelihood: bool = False,
) -> Values:
    """The mean daytime high at the held-out stations, by optimal interpolation of what
    a line in height leaves at the others.

    Args:
        network: The stations.
        held: The stations to estimate, which nothing here reads the temperature of.
        variogram: The largest distance and the number of lags of the semivariance, and
            where to search for the covariance.
        length_scale_times: What to multiply the fitted length scale by.
        height_left_in: Take out the mean alone, not the line.
        by_likelihood: Fit the covariance by maximum likelihood instead.
    """
    known = ~held
    line, left = _departures(network, known, height_left_in)
    places, values = network.positions[known], left[known]
    covariance = _fitted_covariance(places, values, variogram, by_likelihood)
    estimate, _ = mapping.optimal_interpolation(
        values,
        places,
        network.positions[held],
        length_scale_times * covariance.length_scale,
        covariance.variance,
        covariance.noise_variance,
    )
    return line[held] + estimate


def _by_block(scores: Values, blocks: Blocks, keep: Mask) -> list[np.ndarray]:
    # one mean per block, so that a crowded block counts once
    return [
        np.array([np.mean(scores[keep & (blocks == label)])])
        for label in np.unique(blocks[keep])
    ]


def _held_out(estimate: Callable[[Mask], np.ndarray], blocks: Blocks) -> np.ndarray:
    # each block's stations estimated from those outside it, put back in their order
    labels = np.unique(blocks)
    found = np.concatenate([estimate(blocks == label) for label in labels])
    return found[np.argsort(np.argsort(blocks, kind="stable"), kind="stable")]


def run_map(
    knowledge_base: KnowledgeBase, scenario: Entry, network: StationNetwork
) -> list[Outcome]:
    """Map each square of the country from the stations outside it, on squared error.

    The baseline weights the same stations by inverse distance, after the same line in
    height. One variant is of the semivariance itself: the map with the covariance read
    from it, against the map with the likeliest one.
    """
    require_plan(knowledge_base, scenario, ("optimal_interpolation",))
    power = knowledge_base["inverse_distance_weighting"]["settings"]["power"]
    grids = _grids(network, scenario)
    settings = scenario["variogram"]

    def by_distance(held: Mask, neighbours: int | None = None) -> Values:
        line, left = _departures(network, ~held)
        places = network.positions
        return line[held] + scattered.inverse_distance_weighting(
            left[~held], places[~held], places[held], power, neighbours
        )

    everywhere = np.ones(len(network.names), dtype=bool)
    _, left = _departures(network, everywhere)
    far = np.abs(left) >= np.quantile(np.abs(left), 1.0 - scenario["far_share"])
    outcomes = []
    for variant in scenario["variants"]:
        likelihood = variant.get("rival") == "maximum_likelihood"

        def by_covariance(
            held: Mask, variant: Entry = variant, by_likelihood: bool = False
        ) -> Values:
            return map_highs(
                network,
                held,
                settings,
                length_scale_times=variant.get("length_scale_times", 1.0),
                height_left_in=variant.get("height_left_in", False),
                by_likelihood=by_likelihood,
            )

        if likelihood:
            rival = functools.partial(by_covariance, by_likelihood=True)
        else:
            rival = functools.partial(
                by_distance, neighbours=variant.get("rival_neighbours")
            )
        keep = far if variant.get("only_far") else everywhere
        plan, baseline = [], []
        for blocks in grids:
            scores = (_held_out(by_covariance, blocks) - network.highest) ** 2
            rival_scores = (_held_out(rival, blocks) - network.highest) ** 2
            plan += _by_block(scores, blocks, keep)
            baseline += _by_block(rival_scores, blocks, keep)
        limit = "rival_skill_above" if likelihood else "skill_above"
        extra = {
            "rmse": float(np.sqrt(np.mean(plan))),
            "baseline_rmse": float(np.sqrt(np.mean(baseline))),
            "stations": float(np.sum(keep)),
        }
        outcomes.append(
            score_splits(
                variant,
                plan,
                baseline,
                skill_above=scenario["expected"][limit],
                margin_spreads=scenario["expected"]["margin_spreads"],
                extra=extra,
            )
        )
    return outcomes


# --- the error a split claims ---


def run_split(
    knowledge_base: KnowledgeBase, scenario: Entry, network: StationNetwork
) -> list[Outcome]:
    """Hide a region, let each split claim the map's error there from the stations left,
    and compare the claim with the error made.

    The score of a region is |claimed − true|, both root mean squared errors. The
    baseline claims it from random groups of stations, the mean of several draws.
    Where the squares fall is arbitrary, so the whole is done with the grid moved by
    each of the scenario's shifts.
    """
    require_plan(knowledge_base, scenario, ("blocked_cross_validation",))
    settings, split = scenario["variogram"], scenario["random_split"]
    rng = np.random.default_rng(scenario["seed"])

    def squared_errors(among: StationNetwork, held: Mask) -> Values:
        return (map_highs(among, held, settings) - among.highest[held]) ** 2

    def claim(among: StationNetwork, blocks: Blocks) -> float:
        losses = prediction.blocked_cross_validation(
            lambda held: squared_errors(among, held), blocks
        )
        return float(np.sqrt(np.mean(losses)))

    truths, random_claims, left = [], [], []
    for shift in np.array(scenario["grid_shifts_km"], dtype=float):
        regions = square_blocks(network.positions + shift, scenario["region_km"])
        asked = np.flatnonzero(np.bincount(regions) >= scenario["region_stations"])
        for hidden in (regions == region for region in asked):
            truths.append(float(np.sqrt(np.mean(squared_errors(network, hidden)))))
            among = network.where(~hidden)
            left.append((among, among.positions + shift))
            draws = [
                claim(among, random_blocks(len(among.names), split["parts"], rng))
                for _ in range(split["draws"])
            ]
            random_claims.append(float(np.mean(draws)))
    truth, random_claim = np.array(truths), np.array(random_claims)
    expected = scenario["expected"]
    low, high = expected["claim_over_truth_between"]

    def overall(errors: np.ndarray) -> float:
        return float(np.sqrt(np.mean(errors**2)))

    outcomes = []
    for variant in scenario["variants"]:
        claims = np.array(
            [
                claim(among, square_blocks(moved, variant["block_km"]))
                for among, moved in left
            ]
        )
        ratio = overall(claims) / overall(truth)
        extra = {
            "claim": overall(claims),
            "random_claim": overall(random_claim),
            "truth": overall(truth),
            "claim_over_truth": ratio,
            "random_claim_over_truth": overall(random_claim) / overall(truth),
        }
        outcomes.append(
            score_splits(
                variant,
                [np.array([gap]) for gap in np.abs(claims - truth)],
                [np.array([gap]) for gap in np.abs(random_claim - truth)],
                low <= ratio <= high,
                skill_above=expected["skill_above"],
                margin_spreads=expected["margin_spreads"],
                extra=extra,
            )
        )
    return outcomes


# --- the yearly rain ---


def run_yearly_rain(
    knowledge_base: KnowledgeBase, scenario: Entry, network: StationNetwork
) -> list[Outcome]:
    """Estimate the yearly rain of held-out stations with its error, on the CRPS.

    Both methods model the logarithm of the rain as normal, from inputs standardised on
    the stations they learn from. The score is of the rain itself, in mm.
    """
    require_plan(knowledge_base, scenario, ("gaussian_process_regression",))
    gauged = network.where(np.isfinite(network.yearly_rain))
    rain, count = gauged.yearly_rain, len(gauged.names)
    climate = np.column_stack([gauged.positions, gauged.heights, gauged.highest])
    levels = prediction.midpoint_levels(scenario["levels"])
    expected = scenario["expected"]
    low, high = expected["coverage_between"]
    everywhere = np.ones(count, dtype=bool)

    def inputs(held: Mask, columns: slice) -> tuple[np.ndarray, ...]:
        features, target = climate[:, columns], np.log(rain[~held])
        centre, spread = features[~held].mean(axis=0), features[~held].std(axis=0)
        scaled = (features - centre) / spread
        return scaled[~held], target - target.mean(), scaled[held], target.mean()

    def by_process(held: Mask, times: float, columns: slice) -> np.ndarray:
        features, target, queries, centre = inputs(held, columns)
        fitted = kernels.likeliest_kernel(features, target, **scenario["kernel"])
        kernel = kernels.SquaredExponential(
            fitted.amplitude, times * fitted.length_scale, fitted.noise
        )
        mean, variance = kernels.gaussian_process_regression(
            features, target, queries, kernel
        )
        return np.column_stack([centre + mean, np.sqrt(variance + kernel.noise)])

    def by_line(held: Mask) -> np.ndarray:
        features, target, queries, centre = inputs(held, slice(None))
        mean, variance = prediction.normal_linear_prediction(features, target, queries)
        return np.column_stack([centre + mean, np.sqrt(variance)])

    def crps(mean: Values, deviation: Values) -> Values:
        quantiles = np.exp(mean[:, None] + deviation[:, None] * stats.norm.ppf(levels))
        return prediction.quantile_crps(quantiles, rain)

    def inside(mean: Values, deviation: Values) -> Values:
        held = prediction.inside_normal_interval(
            mean - np.log(rain), deviation, expected["interval"]
        )
        return held.astype(float)

    grids = _grids(gauged, scenario)
    rng = np.random.default_rng(scenario["seed"])
    split = scenario["random_split"]
    tenths = [random_blocks(count, split["parts"], rng) for _ in range(split["draws"])]
    outcomes = []
    for variant in scenario["variants"]:
        times = variant.get("length_scale_times", 1.0)
        plan, baseline, held_shares, rival_shares, amounts = [], [], [], [], []
        widths = []
        for blocks in tenths if variant.get("at_random") else grids:
            found = _held_out(
                lambda held, times=times: by_process(held, times, slice(None)), blocks
            ).T
            if variant.get("baseline_without_temperature"):
                rival = _held_out(
                    lambda held: by_process(held, 1.0, slice(3)), blocks
                ).T
            else:
                rival = _held_out(by_line, blocks).T
            scores = _by_block(crps(*found), blocks, everywhere)
            rival_scores = _by_block(crps(*rival), blocks, everywhere)
            # the tenths of one random draw are read together
            at_random = variant.get("at_random")
            plan += [np.concatenate(scores)] if at_random else scores
            baseline += [np.concatenate(rival_scores)] if at_random else rival_scores
            held_shares += _by_block(inside(*found), blocks, everywhere)
            rival_shares += _by_block(inside(*rival), blocks, everywhere)
            amounts += _by_block(rain, blocks, everywhere)
            widths += _by_block(found[1], blocks, everywhere)
        coverage = float(np.mean(held_shares))
        extra = {
            "coverage": coverage,
            "baseline_coverage": float(np.mean(rival_shares)),
            "log_deviation": float(np.mean(widths)),
            "mean_rain": float(np.mean(amounts)),
        }
        outcomes.append(
            score_splits(
                variant,
                plan,
                baseline,
                low <= coverage <= high or not variant.get("judge_interval", False),
                skill_above=expected["skill_above"],
                margin_spreads=expected["margin_spreads"],
                extra=extra,
            )
        )
    return outcomes
