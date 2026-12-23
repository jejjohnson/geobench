"""The scenario on the days ahead of the Florida Current: an average that forgets,
against the last reading and the season."""

from __future__ import annotations

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float, Int, Shaped

from geobench.kb.backends.numpy import fields, series
from geobench.kb.runners.held_out_years import (
    Outcome,
    require_plan,
    root_mean_squares,
    score_splits,
    splits,
)


Dates = Shaped[np.ndarray, " time"]
Series = Float[np.ndarray, " time"]
Days = Bool[np.ndarray, " time"]
Cases = Float[np.ndarray, "lead time"]


def followed(values: Series, alpha: float) -> Series:
    """The average on each day with a reading, a day without one skipped.

    Examples:
        >>> followed(np.array([4.0, np.nan, 0.0]), 0.5).tolist()
        [4.0, nan, 2.0]
    """
    read = np.isfinite(values)
    level = np.full_like(values, np.nan)
    level[read] = series.exponential_smoothing(values[read], alpha)
    return level


def days_ahead(values: Series, leads: list[int]) -> Cases:
    """What comes each number of days after each day, NaN past the end.

    Examples:
        >>> days_ahead(np.array([1.0, 2.0, 3.0]), [1, 2]).tolist()
        [[2.0, 3.0, nan], [3.0, nan, nan]]
    """
    ahead = np.full((len(leads), values.size), np.nan)
    for row, lead in zip(ahead, leads, strict=True):
        row[:-lead] = values[lead:]
    return ahead


def days_late(dates: Dates, values: Series, level: Series) -> float:
    """How far the yearly wave of the average trails that of the readings   [d].

    Both waves are fitted to the whole of the record given.
    """
    read = np.isfinite(values)
    day = dates.astype(int)
    # the wave a quarter of a year apart is its cosine and its sine
    at = np.array([0.0, 365.2425 / 4.0, 365.2425 / 2.0])
    waves = fields.seasonal_cycle(
        day[read], np.column_stack([values, level])[read], at, 1
    )
    mean = (waves[0] + waves[2]) / 2.0
    readings, average = (waves[0] - mean) + 1j * (waves[1] - mean)
    # within half a year either way
    return float(np.angle(average * np.conj(readings)) / (2.0 * np.pi) * 365.2425)


def _season(
    day: Int[np.ndarray, " time"],
    values: Series,
    learned: Days,
    leads: list[int],
    harmonics: int,
) -> tuple[Series, Cases]:
    # the season on each day and on the days ahead of it, fitted to the learned readings
    known = learned & np.isfinite(values)
    ahead = [day + lead for lead in leads]
    fitted = fields.seasonal_cycle(
        day[known], values[known, None], np.concatenate([day, *ahead]), harmonics
    )
    today, *later = fitted.reshape(1 + len(leads), day.size)
    return today, np.array(later)


def _faded(today: Series, departure: Series, learned: Days, leads: list[int]) -> Cases:
    # ρ_τ s_t, with ρ_τ = Σ_t x_{t+τ} s_t / Σ_t s_t² over the learned pairs of days that
    # both have a reading; s is the last departure x itself, or an average of them
    later = days_ahead(np.where(learned, departure, np.nan), leads)
    pairs = np.where(np.isfinite(later) & learned, today, np.nan)
    fade = np.nansum(pairs * later, axis=1) / np.nansum(pairs**2, axis=1)
    return fade[:, None] * today


def run_scenario(
    knowledge_base: KnowledgeBase, scenario: Entry, dates: Dates, values: Series
) -> list[Outcome]:
    """Forecast the days ahead of every reading of each held-out period.

    The average carries on from the years before, and its weight is the one that did
    best on them.

    Args:
        knowledge_base: The knowledge base, with the scenario's sentence.
        scenario: The scenario.
        dates: Every day of the record.
        values: The transport, NaN on a day with no reading   [Sv].
    """
    require_plan(knowledge_base, scenario, ("exponential_smoothing",))
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    outcomes = []
    for variant in scenario["variants"]:
        leads = variant.get("leads_d", scenario["leads_d"])
        truth = days_ahead(values, leads)
        errors, rival_errors, alphas, late, by_lead = [], [], [], [], []
        for split in splits(scenario):
            learned, held = split.before(years), split.held_out(years)
            # both the day of the forecast and the day it is for
            known = learned & (days_ahead(learned.astype(float), leads) == 1.0)
            asked = held & (days_ahead(held.astype(float), leads) == 1.0)
            today, ahead = _season(
                dates.astype(int), values, learned, leads, scenario["harmonics"]
            )
            # what the average leaves to the season, if anything
            apart = variant.get("season_apart", False)
            base, base_ahead = (today, ahead) if apart else (0.0 * today, 0.0 * ahead)
            given = [variant["alpha"]] if "alpha" in variant else scenario["alphas"]
            levels = {alpha: followed(values - base, alpha) for alpha in given}
            expected = levels
            if variant.get("fades", False):
                expected = {
                    alpha: _faded(level, values - base, learned, leads)
                    for alpha, level in levels.items()
                }
            squares = {
                alpha: (base_ahead + level - truth) ** 2
                for alpha, level in expected.items()
            }
            alpha = min(squares, key=lambda a: np.nanmean(squares[a][known]))
            rivals = {
                "last_reading": np.broadcast_to(values, truth.shape),
                "season": ahead,
                "fading_departure": ahead
                + _faded(values - today, values - today, learned, leads),
            }
            misses = (rivals[variant.get("rival", "last_reading")] - truth) ** 2
            asked &= np.isfinite(squares[alpha])
            errors.append(squares[alpha][asked])
            rival_errors.append(misses[asked])
            alphas.append(alpha)
            late.append(days_late(dates, values, base + levels[alpha]))
            by_lead.append(
                [np.sum(of, axis=1, where=asked) for of in (squares[alpha], misses)]
            )
        ours, theirs = np.sum(by_lead, axis=0)
        by_lead_skill = 1.0 - ours / theirs
        limit = scenario["expected"]["skill_above"]
        won = np.flatnonzero(by_lead_skill > limit)
        outcomes.append(
            score_splits(
                variant,
                errors,
                rival_errors,
                skill_above=limit,
                margin_spreads=scenario["expected"]["margin_spreads"],
                extra={
                    **root_mean_squares(errors, rival_errors),
                    "alpha_min": float(min(alphas)),
                    "alpha_max": float(max(alphas)),
                    "days_late": float(np.mean(late)),
                    # 0 when it beats the rival at none of them
                    "first_lead_won_d": float(leads[won[0]]) if won.size else 0.0,
                    "leads_won": float(won.size),
                    "leads_lost": float(np.sum(by_lead_skill < -limit)),
                    "forecasts": float(sum(of.size for of in errors)),
                },
            )
        )
    return outcomes
