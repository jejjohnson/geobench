"""The scenario on the looks at methane sources: whether a leak seen once is seen at the
next look, from the time between the two."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Float

from geobench.kb.backends.numpy import statistics, switching
from geobench.kb.runners.held_out_years import Outcome, require_admitted, score_splits
from geobench.kb.runners.plume_tables import parts_of_the_basin
from geobench.worlds.observers.looks import NextLooks


Chances = Float[np.ndarray, " look"]
Forecast = Callable[[NextLooks], Chances]


def _on_off(
    known: NextLooks, scenario: Entry, misses: bool
) -> tuple[Forecast, Float[np.ndarray, " param"]]:
    fit = scenario["fit"]
    starts = list(
        itertools.product(
            fit["seen_starts"], fit["share_starts"], fit["memory_starts_h"]
        )
    )
    limits = [fit["seen_limits"], fit["share_limits"], fit["memory_limits_h"]]
    weights = switching.two_state_markov_chain(
        known.seen, known.hours, starts, limits, misses
    )
    return lambda asked: switching.on_off_curve(weights, asked.hours), weights


def _logistic(known: NextLooks, iterations: int) -> Forecast:
    weights = statistics.logistic_regression(known.seen, known.hours, iterations)
    return lambda asked: statistics.logistic_curve(weights, asked.hours)


def _same_share(known: NextLooks) -> Forecast:
    share = np.mean(known.seen)
    return lambda asked: np.full(asked.hours.size, share)


def own_share(looks: NextLooks, usual: float, weight: float) -> Chances:
    """(k + m s) / (n + m): each source's share of sightings, pulled to the usual one.

    Args:
        looks: The looks to forecast, with the source's k sightings in n looks so far.
        usual: s, the share for every source.
        weight: m, how many looks the usual share counts for.

    Examples:
        >>> one = np.ones(1)
        >>> own_share(NextLooks(*[one] * 5, 4 * one, one), 0.5, 2.0).tolist()
        [0.3333333333333333]
    """
    hits = looks.sightings_so_far + weight * usual
    return hits / (looks.looks_so_far + weight)


def _own_share(known: NextLooks, weights: Sequence[float]) -> Forecast:
    usual = float(np.mean(known.seen))
    errors = [np.mean((own_share(known, usual, m) - known.seen) ** 2) for m in weights]
    best = weights[int(np.argmin(errors))]
    return lambda asked: own_share(asked, usual, best)


def _by_wait(
    hours: Chances, seen: Chances, chances: Chances, edges: Sequence[float]
) -> dict[str, float]:
    # what was seen, and the mean chance given, for the waits between each two edges
    group = np.searchsorted(edges, hours)
    found = {}
    for g in np.unique(group):
        found |= {
            f"wait_{g + 1}_looks": float(np.sum(group == g)),
            f"wait_{g + 1}_seen": float(np.mean(seen[group == g])),
            f"wait_{g + 1}_chance": float(np.mean(chances[group == g])),
        }
    return found


def run_seen_again(
    knowledge_base: KnowledgeBase, scenario: Entry, looks: Mapping[int, NextLooks]
) -> list[Outcome]:
    """Give each look that follows a sighting its chance of seeing the source again.

    Scored on the squared error of the chance (the Brier score), on each part of the
    basin in turn, with everything fitted on the other parts. The rival gives every look
    the same chance, unless the variant names another.

    Args:
        knowledge_base: Its entries.
        scenario: The scenario.
        looks: The looks that follow a sighting, by how near one another the plumes of
            a source lie   [m].

    Raises:
        LookupError: If a variant names a strategy that selection does not admit.
    """
    binding = knowledge_base["chance_seen_again_by_wait"]["bindings"]
    iterations = binding["logistic_regression"]["sizes"]["I"]
    expected = scenario["expected"]
    outcomes = []
    for variant in scenario["variants"]:
        strategy = variant["strategy"]
        require_admitted(knowledge_base, scenario, strategy)
        table = looks[variant.get("grouped_within_m", scenario["grouped_within_m"])]
        table = table.where(table.hours >= variant.get("waits_from_h", 0.0))
        # cut along the longitude, or for a variant that says so along the latitude
        across = variant.get("cut_along", "longitudes")
        cut = dataclasses.replace(table, longitudes=getattr(table, across))
        part = parts_of_the_basin(cut, scenario["parts"])
        scores, rival_scores, fitted = [], [], []
        chances = np.empty(table.seen.size)
        for held in range(scenario["parts"]):
            known, asked = table.where(part != held), table.where(part == held)
            longest = variant.get("fit_within_h", np.inf)
            fitted_on = known.where(known.hours <= longest)
            if strategy == "logistic_regression":
                forecast = _logistic(fitted_on, iterations)
            else:
                misses = variant.get("misses", True)
                forecast, weights = _on_off(fitted_on, scenario, misses)
                fitted.append(weights)
            rival = {
                "same_share": lambda known=known: _same_share(known),
                "logistic": lambda known=known: _logistic(known, iterations),
                "own_share": lambda known=known: _own_share(
                    known, scenario["own_share_weights"]
                ),
            }[variant.get("rival", "same_share")]()
            chances[part == held] = forecast(asked)
            scores.append((chances[part == held] - asked.seen) ** 2)
            rival_scores.append((rival(asked) - asked.seen) ** 2)
        extra = {"looks": float(table.seen.size), "seen": float(np.mean(table.seen))}
        extra |= _by_wait(table.hours, table.seen, chances, scenario["wait_edges_h"])
        if fitted:
            for name, of in zip(
                ("seen_while_on", "share_on", "memory_h"),
                np.transpose(fitted),
                strict=True,
            ):
                extra |= {f"{name}_min": float(min(of)), f"{name}_max": float(max(of))}
        outcomes.append(
            score_splits(
                variant,
                scores,
                rival_scores,
                skill_above=expected["skill_above"],
                margin_spreads=expected["margin_spreads"],
                extra=extra,
            )
        )
    return outcomes
