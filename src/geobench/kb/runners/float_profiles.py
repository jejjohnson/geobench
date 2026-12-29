"""The scenarios on one Argo float: the depths it did not read, and the salinity its
sensor lost."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Iterable, Sequence

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Float

from geobench.core.fields import EstimatedReadings
from geobench.kb.backends.numpy import kernels, prediction, profiles
from geobench.kb.runners.held_out_years import (
    Outcome,
    require_plan,
    root_mean_squares,
    score_splits,
)
from geobench.worlds.observers.argo import Profile


Readings = Float[np.ndarray, "reading column"]
Values = Float[np.ndarray, " case"]


def _full(readings: Sequence[Profile], scenario: Entry) -> list[Profile]:
    return [profile for profile in readings if profile.is_full(**scenario["profile"])]


# --- the missing depths ---


def _line(positions: Values, values: Values, queries: Values) -> Values:
    return np.interp(queries, positions, values)


_RIVALS = {"line": _line, "monotone": profiles.monotone_interpolation}


def _hidden_depths(
    profile: Profile, scenario: Entry, variant: Entry, rng: np.random.Generator
) -> tuple[Values, Values, Values]:
    # squared errors of the spline and of its rival at the hidden readings, and how much
    # farther the spline goes outside its two kept readings than the water does
    pressure, truth = profile.pressure, profile.temperature
    read = truth
    if "reading_error" in variant:
        read = truth + variant["reading_error"] * rng.standard_normal(truth.size)
    every = variant.get("keep_one_in", scenario["keep_one_in"])
    top, bottom = variant.get("depths", (-np.inf, np.inf))
    rival = _RIVALS[variant.get("rival", "line")]
    squares, rival_squares, beyond = [], [], []
    for start in range(every):
        kept = np.arange(start, truth.size, every)
        level = np.arange(kept[0], kept[-1])
        # neither the kept readings, nor what is above the first or below the last
        hidden = level[(level - start) % every > 0]
        depth = pressure[hidden]
        hidden = hidden[(depth >= top) & (depth < bottom)]
        known = (pressure[kept], read[kept])
        curve = profiles.cubic_spline_interpolation(*known, pressure[hidden])
        other = rival(*known, pressure[hidden])
        squares.append((curve - truth[hidden]) ** 2)
        rival_squares.append((other - truth[hidden]) ** 2)
        above = (hidden - start) // every
        ends = np.sort(np.stack([known[1][above], known[1][above + 1]]), axis=0)

        def outside(values: Values, ends: np.ndarray = ends) -> Values:
            return np.maximum(np.maximum(ends[0] - values, values - ends[1]), 0.0)

        beyond.append(outside(curve) - outside(truth[hidden]))
    return tuple(np.concatenate(part) for part in (squares, rival_squares, beyond))


def run_depths(
    knowledge_base: KnowledgeBase, scenario: Entry, readings: Sequence[Profile]
) -> list[Outcome]:
    """Thin every profile's temperature, draw a curve through what is left, and compare
    with the readings taken out.

    Args:
        knowledge_base: The entries.
        scenario: The scenario.
        readings: The float's profiles, in the order it made them.
    """
    require_plan(knowledge_base, scenario, ("cubic_spline_interpolation",))
    full = _full(readings, scenario)
    stretches = np.array_split(np.arange(len(full)), scenario["stretches"])
    limits = scenario["expected"]
    outcomes = []
    for variant in scenario["variants"]:
        rng = np.random.default_rng(scenario["seed"])
        errors, rival_errors, beyond = [], [], []
        for stretch in stretches:
            found = [_hidden_depths(full[i], scenario, variant, rng) for i in stretch]
            for part, kept in zip(
                zip(*found, strict=True), (errors, rival_errors, beyond), strict=True
            ):
                kept.append(np.concatenate(part))
        outside = np.concatenate(beyond)
        share = float(np.mean(outside > limits["overshoot_beyond"]))
        extra = {
            **root_mean_squares(errors, rival_errors),
            "overshoot_share": share,
            "largest_overshoot": float(np.max(outside)),
            "profiles": float(len(full)),
        }
        if variant.get("judge_overshoot"):
            passed = share <= limits["overshoot_share_below"]
            outcome = score_splits(variant, errors, rival_errors, passed, extra=extra)
        else:
            above = limits["skill_above"]
            outcome = score_splits(
                variant,
                errors,
                rival_errors,
                skill_above=above,
                margin_spreads=limits["margin_spreads"],
                extra=extra,
            )
        outcomes.append(outcome)
    return outcomes


# --- the lost salinity ---


@dataclasses.dataclass(frozen=True)
class _Draw:
    # what one split and one draw give a method: which readings it learns from
    split: int
    draw: int
    at_random: bool
    among: int | None


def _table(readings: Sequence[Profile], numbers: Iterable[int]) -> Readings:
    # temperature, pressure and salinity of every reading, and the number of its
    # profile, profile after profile
    columns = []
    for number in numbers:
        p = readings[number]
        profile = np.full(p.pressure.size, float(number))
        columns.append(
            np.column_stack([p.temperature, p.pressure, p.salinity, profile])
        )
    return np.concatenate(columns)


def _estimates(
    rows: Float[np.ndarray, "column row"], readings: Sequence[Profile]
) -> EstimatedReadings:
    # the columns that `run_salinity` stacks, by name; the methods state variances
    splits, draws, profiles = rows[:3].astype(int)
    pressure, temperature, truth, guess, variance, rival, rival_variance = rows[3:]
    return EstimatedReadings(
        splits=splits,
        draws=draws,
        profiles=profiles,
        days=np.array([profile.day for profile in readings])[profiles],
        pressure=pressure,
        temperature=temperature,
        reference=truth,
        prediction=guess,
        spread=np.sqrt(variance),
        rival=rival,
        rival_spread=np.sqrt(rival_variance),
    )


def _share_inside(
    misses: Sequence[Values], variances: Sequence[Values], interval: float
) -> float:
    deviation = np.sqrt(np.concatenate(variances))
    held = prediction.inside_normal_interval(
        np.concatenate(misses), deviation, interval
    )
    return float(np.mean(held))


def run_salinity(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    readings: Sequence[Profile],
    keep: Callable[[str, EstimatedReadings], None] | None = None,
) -> list[Outcome]:
    """Give the salinity of each stretch of the float's life from its temperature and
    pressure, by what readings of the other stretches taught.

    Args:
        knowledge_base: The entries.
        scenario: The scenario.
        readings: The float's profiles, in the order it made them. Those with too few
            readings of a good salinity are left out.
        keep: Called with the name and the estimates of every variant marked
            ``save_fields`` in the scenario, at every depth.
    """
    require_plan(knowledge_base, scenario, ("gaussian_process_regression",))
    salted = _full([profile.with_salinity() for profile in readings], scenario)
    stretches = np.array_split(np.arange(len(salted)), scenario["stretches"])
    limits = scenario["expected"]
    low, high = limits["coverage_between"]
    most = max(v.get("readings", scenario["readings"]) for v in scenario["variants"])

    @functools.cache
    def drawn(case: _Draw) -> tuple[Readings, Readings]:
        # the readings to learn from, in a random order, and those asked about
        rng = np.random.default_rng([scenario["seed"], case.split, case.draw])
        if case.at_random:
            order = rng.permutation(_table(salted, range(len(salted))))
            size = len(order) // scenario["stretches"]
            asked, pool = order[:size], order[size:]
        else:
            held = stretches[case.split]
            others = np.setdiff1d(np.arange(len(salted)), held)
            if case.among is not None:
                others = rng.choice(others, case.among, replace=False)
            asked = _table(salted, held)
            pool = _table(salted, others)
        learnt = pool[rng.choice(len(pool), most, replace=False)]
        return learnt, asked[:: scenario["score_one_in"]]

    def inputs(case: _Draw, count: int) -> tuple[np.ndarray, ...]:
        # temperature and pressure in units of the first readings', and the salinity
        learnt, asked = drawn(case)
        first = learnt[: scenario["readings"], :2]
        centre, spread = first.mean(axis=0), first.std(axis=0)
        features = (learnt[:count, :2] - centre) / spread
        return features, learnt[:count, 2], (asked[:, :2] - centre) / spread

    @functools.cache
    def fitted(case: _Draw) -> kernels.SquaredExponential:
        # on no more than the scenario's own number of readings
        features, targets, _ = inputs(case, scenario["readings"])
        return kernels.likeliest_kernel(
            features, targets - targets.mean(), **scenario["kernel"]
        )

    @functools.cache
    def by_process(case: _Draw, count: int, times: float) -> tuple[Values, Values]:
        # the salinity asked about, and the variance of a reading of it
        features, targets, queries = inputs(case, count)
        likeliest, centre = fitted(case), targets.mean()
        kernel = dataclasses.replace(
            likeliest, length_scale=times * likeliest.length_scale
        )
        mean, variance = kernels.gaussian_process_regression(
            features, targets - centre, queries, kernel
        )
        return centre + mean, variance + kernel.noise

    @functools.cache
    def by_polynomial(case: _Draw) -> tuple[Values, Values]:
        features, targets, queries = inputs(case, scenario["readings"])
        degree = scenario["polynomial_degree"]
        return prediction.normal_linear_prediction(
            profiles.polynomial_features(features, degree),
            targets,
            profiles.polynomial_features(queries, degree),
        )

    outcomes = []
    for variant in scenario["variants"]:
        top, bottom = variant.get("depths", (-np.inf, np.inf))
        misses, rival_misses, variances, rival_variances = [], [], [], []
        draw_skills = []
        saved: list[np.ndarray] = []
        for split in range(scenario["stretches"]):
            found = []
            for draw in range(scenario["draws"]):
                case = _Draw(
                    split,
                    draw,
                    variant.get("at_random", False),
                    variant.get("profiles"),
                )
                plan = by_process(
                    case,
                    variant.get("readings", scenario["readings"]),
                    variant.get("length_scale_times", 1.0),
                )
                if variant.get("rival") == "process":
                    # the plan as the baseline variant runs it
                    usual = dataclasses.replace(case, among=None)
                    rival = by_process(usual, scenario["readings"], 1.0)
                else:
                    rival = by_polynomial(case)
                temperature, pressure, truth, numbers = drawn(case)[1].T
                if keep is not None and variant.get("save_fields"):
                    which = np.full((2, truth.size), [[split + 1.0], [draw + 1.0]])
                    known = [numbers, pressure, temperature, truth]
                    saved.append(np.stack([*which, *known, *plan, *rival]))
                asked = (pressure >= top) & (pressure < bottom)
                miss, rival_miss = (plan[0] - truth)[asked], (rival[0] - truth)[asked]
                draw_skills.append(1.0 - np.mean(miss**2) / np.mean(rival_miss**2))
                found.append([miss, rival_miss, plan[1][asked], rival[1][asked]])
            for part, kept in zip(
                zip(*found, strict=True),
                (misses, rival_misses, variances, rival_variances),
                strict=True,
            ):
                kept.append(np.concatenate(part))
        if keep is not None and saved:
            keep(variant["id"], _estimates(np.concatenate(saved, axis=1), salted))
        errors = [miss**2 for miss in misses]
        rival_errors = [miss**2 for miss in rival_misses]
        coverage = _share_inside(misses, variances, limits["interval"])
        rival_coverage = _share_inside(
            rival_misses, rival_variances, limits["interval"]
        )
        worthwhile = variant.get("worthwhile", False)
        above = limits["worthwhile_gain" if worthwhile else "skill_above"]
        draws_won = float(np.mean(np.array(draw_skills) > above))
        extra = {
            **root_mean_squares(errors, rival_errors),
            "coverage": coverage,
            "baseline_coverage": rival_coverage,
            "draws_won": draws_won,
            "profiles": float(len(salted)),
        }
        passed = low <= coverage <= high or not variant.get("judge_interval", False)
        if worthwhile:
            passed = passed and draws_won >= limits["draws_won_above"]
        outcomes.append(
            score_splits(
                variant,
                errors,
                rival_errors,
                passed,
                skill_above=above,
                margin_spreads=limits["margin_spreads"],
                extra=extra,
            )
        )
    return outcomes
