"""The scenarios on the monthly climate indices: all of them forecast together by one
linear rule, and the global temperature explained by its warming and El Niño."""

from __future__ import annotations

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float

from geobench.kb.backends.numpy import fields, forecast, prediction
from geobench.kb.runners.held_out_years import (
    Outcome,
    Split,
    require_plan,
    root_mean_squares,
    score_splits,
    splits,
)
from geobench.worlds.observers.indices import MONTHS, MonthlyIndices


INDICES = ("nina34", "nao", "ao", "pdo", "global_temperature")
Table = Float[np.ndarray, "time index"]
Series = Float[np.ndarray, " time"]
Months = Bool[np.ndarray, " time"]


# --- all the indices three months ahead ---


def _hindcast(
    record: MonthlyIndices, scenario: Entry, variant: Entry, split: Split
) -> tuple[Float[np.ndarray, "start index"], Float[np.ndarray, "start index"]]:
    # squared errors of the plan and of its rival, one row per start
    lead = variant.get("lead_months", scenario["lead_months"])
    learned = split.before(record.years)
    names = [name for name in INDICES if name != variant.get("left_out")]
    departures = fields.monthly_departures(record.table(names), record.months, learned)
    departures /= np.std(departures[learned], axis=0)
    past = departures[learned]
    # every start and the month it is checked against lie in the held-out years
    held = np.flatnonzero(split.held_out(record.years))
    begin, verify = held[:-lead], held[lead:]
    if "start_months" in variant:
        kept = np.isin(record.months[begin], variant["start_months"])
        begin, verify = begin[kept], verify[kept]
    model = forecast.linear_inverse_model(
        past[-variant.get("rule_months", len(past)) :],
        variant.get("patterns", scenario["patterns"]),
        variant.get("fit_lag_months", scenario["fit_lag_months"]),
    )
    predicted = forecast.forecast(model, departures[begin], lead)
    if variant.get("rival") == "fading_departure":
        rival = forecast.fading_departure(past, departures[begin], lead)
    else:
        rival = departures[begin]
    judged = [names.index(name) for name in variant.get("indices", names)]
    truth = departures[verify]
    return (
        ((predicted - truth) ** 2)[:, judged],
        ((rival - truth) ** 2)[:, judged],
    )


def run_index_forecast(
    knowledge_base: KnowledgeBase, scenario: Entry, record: MonthlyIndices
) -> list[Outcome]:
    """Forecast every index from the months before each held-out period, and compare
    with each index left to itself."""
    require_plan(knowledge_base, scenario, ("linear_inverse_model",))
    outcomes = []
    for variant in scenario["variants"]:
        pairs = [
            _hindcast(record, scenario, variant, split) for split in splits(scenario)
        ]
        errors, rival_errors = (
            [part.ravel() for part in parts] for parts in zip(*pairs, strict=True)
        )
        outcomes.append(
            score_splits(
                variant,
                errors,
                rival_errors,
                skill_above=scenario["expected"]["skill_above"],
                margin_spreads=scenario["expected"]["margin_spreads"],
                extra=root_mean_squares(errors, rival_errors),
            )
        )
    return outcomes


# --- the global temperature, from its warming and El Niño ---


def _basis(record: MonthlyIndices, learned: Months, lag: int) -> Table:
    # decades from the middle of the record, and Niño 3.4 `lag` months before
    decades = (record.years + (record.months - 0.5) / MONTHS) / 10.0
    nino = fields.monthly_departures(record.table(["nina34"]), record.months, learned)[
        :, 0
    ]
    earlier = np.full_like(nino, np.nan)
    earlier[lag:] = nino[: len(nino) - lag]
    return np.stack([decades - np.mean(decades), earlier], axis=1)


def _between(record: MonthlyIndices, period: list[list[int]]) -> Months:
    # the months from the first (year, month) of a period to its last
    counted = MONTHS * record.years + record.months
    first, last = (MONTHS * year + month for year, month in period)
    return (counted >= first) & (counted <= last)


def _successive_correlation(misses: Series) -> float:
    return float(np.corrcoef(misses[:-1], misses[1:])[0, 1])


def run_index_response(
    knowledge_base: KnowledgeBase, scenario: Entry, record: MonthlyIndices
) -> list[Outcome]:
    """Estimate the global temperature of each held-out period from the months outside
    it, and compare with a straight line in time or with the scenario's own fit."""
    require_plan(knowledge_base, scenario, ("ordinary_least_squares",))
    limits = scenario["expected"]
    truth = record.values["global_temperature"]
    dust = _between(record, scenario["eruption"])
    outcomes = []
    for variant in scenario["variants"]:
        lag = variant.get("lag_months", scenario["lag_months"])
        read = truth.copy()
        if "misread" in variant:
            month = variant["misread"]["month"]
            read[_between(record, [month, month])] = variant["misread"]["value"]
        against_the_plan = variant.get("rival") == "the_plan"
        # the scenario's own fit read every month as it was
        rival_read = truth if against_the_plan else read
        errors, rival_errors, held_shares, signed = [], [], [], []
        weights, rival_weights = [], []
        for split in splits(scenario):
            held = split.held_out(record.years)
            usual = ~held & (record.years >= scenario["since"])
            learned = ~held & (record.years >= variant.get("since", scenario["since"]))
            if variant.get("leave_out_the_eruption"):
                learned &= ~dust
                held &= ~dust
            basis = _basis(record, usual, lag)
            learned &= np.isfinite(basis[:, 1])
            mean, variance = prediction.normal_linear_prediction(
                basis[learned], read[learned], basis[held]
            )
            # the plan's own months, or the warming alone
            columns = slice(None) if against_the_plan else slice(1)
            months = usual if against_the_plan else learned
            rival = prediction.linear_prediction(
                basis[months, columns], rival_read[months], basis[held, columns]
            )
            misses = mean - truth[held]
            signed.append(misses)
            errors.append(misses**2)
            rival_errors.append((rival - truth[held]) ** 2)
            held_shares.append(
                prediction.inside_normal_interval(
                    misses, np.sqrt(variance), limits["interval"]
                )
            )
            weights.append(prediction.line_weights(basis[learned], read[learned])[1:])
            rival_weights.append(
                prediction.line_weights(basis[usual], truth[usual])[1:]
            )
        coverage = float(np.mean(np.concatenate(held_shares)))
        # how alike the misfits of one month and the next are, within each period
        memory = float(np.mean([_successive_correlation(part) for part in signed]))
        warming, nino = np.mean(weights, axis=0)
        usual_warming, usual_nino = np.mean(rival_weights, axis=0)
        extra = {
            **root_mean_squares(errors, rival_errors),
            "warming_per_decade": float(warming),
            "warming_per_nino_degree": float(nino),
            # the same two from the scenario's own months
            "usual_warming_per_decade": float(usual_warming),
            "usual_warming_per_nino_degree": float(usual_nino),
            "coverage": coverage,
            "least_coverage": float(min(np.mean(part) for part in held_shares)),
            "misfit_memory": memory,
        }
        if variant.get("judge_interval"):
            lowest, highest = limits["coverage"]
            worst = variant["judge_interval"] == "worst_period"
            share = extra["least_coverage" if worst else "coverage"]
            inside = lowest <= share <= highest
            outcome = score_splits(variant, errors, rival_errors, inside, extra=extra)
        else:
            above = limits["gain_worth_having" if against_the_plan else "skill_above"]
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
