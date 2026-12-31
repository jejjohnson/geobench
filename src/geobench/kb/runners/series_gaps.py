"""The series-gap scenario: a daily record that was really measured, blocks of its days
withheld, and how well the plan's estimate and its interval hold on the withheld days.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float

from geobench.core.fields import FilledSeries
from geobench.kb.backends.numpy import prediction, series
from geobench.kb.backends.numpy.forecast import mse_skill_score


@dataclasses.dataclass(frozen=True)
class Record:
    """A daily record and the days withheld from the solver.

    Args:
        days: Every day, counted from the first   [d].
        values: The readings, NaN where there is none.
        withheld: The days read by the instrument and hidden from the solver.
    """

    days: Float[np.ndarray, " time"]
    values: Float[np.ndarray, " time"]
    withheld: Bool[np.ndarray, " time"]

    @property
    def visible(self) -> Float[np.ndarray, " time"]:
        """The readings the solver sees, NaN elsewhere."""
        return np.where(self.withheld, np.nan, self.values)


@dataclasses.dataclass(frozen=True)
class Outcome:
    """How a variant's estimate did on the withheld days.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        error: √(mean (μ − y)²) of the plan   [value].
        baseline_error: The same for the scenario's baseline   [value].
        skill: 1 − (error / baseline error)²: 0 is no better than the baseline.
        coverage: The share of withheld readings inside the plan's interval.
        assumed: The covariance the variant ran with.
        smoother_gap: The largest difference between the smoother's mean and a dense
            Gaussian process given the same readings   [value].
        filter_gap: The same for the forward pass, against the process given only the
            readings up to the last day   [value].
        passed: Whether the skill, the coverage and the gaps are within the
            scenario's limits.
    """

    variant: str
    expect: str
    error: float
    baseline_error: float
    skill: float
    coverage: float
    assumed: series.ExponentialCovariance
    smoother_gap: float
    filter_gap: float
    passed: bool

    @property
    def as_expected(self) -> bool:
        """Whether the outcome matches what the scenario expects."""
        return self.passed == (self.expect == "pass")

    @property
    def summary(self) -> str:
        """One line for a report."""
        return (
            f"error {self.error:.2f} against {self.baseline_error:.2f} for the "
            f"baseline (skill {self.skill:+.3f}), interval held {self.coverage:.1%}"
        )

    def scores(self) -> dict[str, float]:
        """The outcome's numbers, for the run's metrics file."""
        return {
            "error": self.error,
            "baseline_error": self.baseline_error,
            "skill": self.skill,
            "coverage": self.coverage,
            "time_scale_d": self.assumed.time_scale,
            "variance": self.assumed.variance,
            "noise_variance": self.assumed.noise_variance,
            "smoother_gap": self.smoother_gap,
            "filter_gap": self.filter_gap,
        }


def withhold_blocks(
    values: Float[np.ndarray, " time"],
    share: float,
    block_days: int,
    rng: np.random.Generator,
) -> Bool[np.ndarray, " time"]:
    """Whole blocks of measured days, drawn until they hold a share of the readings.

    Examples:
        >>> held = withhold_blocks(np.ones(100), 0.2, 10, np.random.default_rng(0))
        >>> int(held.sum())
        20
    """
    read = np.isfinite(values)
    withheld = np.zeros(values.size, dtype=bool)
    blocks = np.arange(values.size // block_days)
    for block in rng.permutation(blocks):
        if withheld.sum() >= share * read.sum():
            break
        days = slice(block * block_days, (block + 1) * block_days)
        # only a block read on every day; two that meet make one longer gap
        withheld[days] = read[days].all()
    return withheld


def gaps_to_gaussian_process(
    days: Float[np.ndarray, " time"],
    visible: Float[np.ndarray, " time"],
    prior: series.ExponentialCovariance,
) -> tuple[float, float]:
    """How far the smoother, and the filter on the middle day, are from a dense process.

    The smoother is compared given every reading. The filter knows only the past, so it
    is compared with a process that is given the readings up to that day and no later.
    """
    dense, _ = series.gaussian_process(days, visible, prior)
    smoothed, _ = series.kalman_smoother(days, visible, prior)
    middle = days.size // 2
    past = np.where(np.arange(days.size) <= middle, visible, np.nan)
    dense_past, _ = series.gaussian_process(days, past, prior)
    filtered = prior.mean + series.kalman_filter(days, visible, prior).mean
    return (
        float(np.max(np.abs(smoothed - dense))),
        float(abs(filtered[middle] - dense_past[middle])),
    )


def selected_plan(knowledge_base: KnowledgeBase, scenario: Entry) -> tuple[str, ...]:
    """The best feasible plan for the sentence, one strategy per clause.

    Raises:
        LookupError: If selection leaves no feasible plan.
    """
    sentence = knowledge_base[scenario["sentence"]]
    _, plans = selection.select_sentence(knowledge_base, sentence)
    feasible = [plan for plan in plans if plan.feasible]
    if not feasible:
        raise LookupError(f"no feasible plan for {sentence['id']}")
    return feasible[0].strategies


def run_scenario(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    days: Float[np.ndarray, " time"],
    values: Float[np.ndarray, " time"],
    keep: Callable[[str, FilledSeries], None] | None = None,
) -> list[Outcome]:
    """Fill the withheld days under every variant, and score them against the readings.

    Args:
        knowledge_base: The entries.
        scenario: The scenario.
        days: Every day of the record, in order   [d].
        values: The readings, NaN where there is none.
        keep: Called with the name and the filled record of every variant marked
            ``save_fields`` in the scenario, its days as in ``days``.

    Raises:
        KeyError: If the bench has no notation of the plan.
    """
    (strategy,) = selected_plan(knowledge_base, scenario)
    if strategy != "kalman_smoother":
        raise KeyError(f"the series bench has no notation of {strategy}")
    split = scenario["split"]
    rng = np.random.default_rng(scenario["seed"])
    withheld = withhold_blocks(values, split["share"], split["block_days"], rng)
    record = Record(days, values, withheld)
    visible, truth = record.visible, values[withheld]
    # --- baseline: a straight line between the days on either side ---
    seen = np.isfinite(visible)
    filled = np.interp(days, days[seen], visible[seen])
    line = filled[withheld]
    baseline_error = float(np.sqrt(np.mean((line - truth) ** 2)))
    # --- the plan, its covariance fitted to the visible days ---
    fit = scenario["fit"]
    fitted = series.fit_covariance(
        days,
        visible,
        time_scale=(fit["time_scale_d"]["start"], *fit["time_scale_d"]["between"]),
        variance_share=(
            fit["variance_share"]["start"],
            *fit["variance_share"]["between"],
        ),
        noise_share=(fit["noise_share"]["start"], *fit["noise_share"]["between"]),
    )
    expected = scenario["expected"]
    low, high = expected["coverage_between"]
    outcomes = []
    for variant in scenario["variants"]:
        assumed = dataclasses.replace(
            fitted,
            time_scale=fitted.time_scale * variant.get("time_scale_factor", 1.0),
        )
        mean, variance = series.kalman_smoother(days, visible, assumed)
        residual = mean[withheld] - truth
        # a withheld reading carries the reading error too: v + σ_ε²
        stated = np.sqrt(variance + assumed.noise_variance)
        spread = stated[withheld]
        if keep is not None and variant.get("save_fields"):
            drawn = scenario["paths"]
            chance = np.random.default_rng(drawn["seed"])
            paths = series.smoother_paths(
                days, visible, assumed, drawn["count"], chance
            )
            # as the instrument would read them, its error included
            noise = np.sqrt(assumed.noise_variance)
            paths += noise * chance.standard_normal(paths.shape)
            keep(
                variant["id"],
                FilledSeries(days, mean, stated, filled, values, seen, withheld, paths),
            )
        error = float(np.sqrt(np.mean(residual**2)))
        held = prediction.inside_normal_interval(residual, spread, expected["interval"])
        coverage = float(np.mean(held))
        skill = mse_skill_score(mean[withheld], line, truth)
        # the dense process is cubic, so it is run on the first days only
        window = slice(scenario["dense_check_days"])
        gaps = gaps_to_gaussian_process(days[window], visible[window], assumed)
        passed = (
            skill > expected["skill_above"]
            and low <= coverage <= high
            and max(gaps) < expected["gap_below"]
        )
        outcomes.append(
            Outcome(
                variant["id"],
                variant["expect"],
                error,
                baseline_error,
                skill,
                coverage,
                assumed,
                *gaps,
                passed,
            )
        )
    return outcomes
