"""What the station scenarios share: years held out in several splits, the plan a
variant runs, and the outcome of a variant scored on every held-out year."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float, Int

from geobench.scores.rules import beyond_spread


@dataclasses.dataclass(frozen=True)
class Split:
    """The days a method learns from and those it is scored on, the past and the future.

    Args:
        first: The first held-out year.
        last: The last one.
    """

    first: int
    last: int

    def before(self, years: Int[np.ndarray, " time"]) -> Bool[np.ndarray, " time"]:
        """Which days come before the held-out years.

        Examples:
            >>> Split(2001, 2002).before(np.array([2000, 2001, 2003])).tolist()
            [True, False, False]
        """
        return years < self.first

    def held_out(self, years: Int[np.ndarray, " time"]) -> Bool[np.ndarray, " time"]:
        """Which days are in the held-out years.

        Examples:
            >>> Split(2001, 2002).held_out(np.array([2000, 2001, 2003])).tolist()
            [False, True, False]
        """
        return (years >= self.first) & (years <= self.last)


@dataclasses.dataclass(frozen=True)
class Outcome:
    """How a variant did over every split.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        error: The mean score of the plan over every held-out case, smaller is better.
        baseline_error: The same for the scenario's baseline.
        split_skills: The skill in each split, in the scenario's order.
        passed: Whether the scenario's limits hold.
        extra: Other numbers of the runner, such as the coverage.
    """

    variant: str
    expect: str
    error: float
    baseline_error: float
    split_skills: tuple[float, ...]
    passed: bool
    extra: Mapping[str, float] = dataclasses.field(default_factory=dict)

    @property
    def skill(self) -> float:
        """1 − error / baseline error, over all the held-out cases together."""
        return 1.0 - self.error / self.baseline_error

    @property
    def as_expected(self) -> bool:
        """Whether the outcome matches what the scenario expects."""
        return self.passed == (self.expect == "pass")

    @property
    def summary(self) -> str:
        """One line for a report."""
        won = sum(skill > 0.0 for skill in self.split_skills)
        count = len(self.split_skills)
        extra = "".join(f", {name} {value:.3f}" for name, value in self.extra.items())
        return (
            f"score {self.error:.4f} against {self.baseline_error:.4f} for the "
            f"baseline (skill {self.skill:+.3f}, better in {won} of {count} "
            f"splits){extra}"
        )

    def scores(self) -> dict[str, float]:
        """The outcome's numbers, for the run's metrics file."""
        by_split = {
            f"skill_split_{index}": skill
            for index, skill in enumerate(self.split_skills, start=1)
        }
        return {
            "error": self.error,
            "baseline_error": self.baseline_error,
            "skill": self.skill,
            **by_split,
            **self.extra,
        }


def splits(scenario: Entry) -> list[Split]:
    """The scenario's splits, each a pair of years.

    Examples:
        >>> splits({"held_out_years": [[1996, 2005], [2006, 2015]]})[1]
        Split(first=2006, last=2015)
    """
    return [Split(first, last) for first, last in scenario["held_out_years"]]


def wins(
    skill: float,
    split_skills: Sequence[float],
    skill_above: float,
    margin_spreads: float | None,
) -> bool:
    """Whether a skill is a win, and not what the luck of a few splits can give.

    Args:
        skill: The skill over all the cases together.
        split_skills: The skill in each split.
        skill_above: The skill has to be above this.
        margin_spreads: And the mean skill of the splits above this many of their
            standard deviations, which one split alone cannot show; ``None`` asks for
            no margin.

    Examples:
        >>> wins(0.1, (0.1, 0.1, 0.2), 0.0, 1.0), wins(0.1, (0.8, -0.5, 0.1), 0.0, 1.0)
        (True, False)
        >>> wins(0.1, (0.8, -0.5, 0.1), 0.0, None), wins(0.1, (0.1,), 0.0, 1.0)
        (True, False)
    """
    beats = skill > skill_above
    if margin_spreads is None:
        return beats
    enough = len(split_skills) > 1
    return beats and enough and beyond_spread(split_skills, margin_spreads)


def score_splits(
    variant: Entry,
    scores: Sequence[Float[np.ndarray, " case"]],
    baseline_scores: Sequence[Float[np.ndarray, " case"]],
    passed: bool = True,
    skill_above: float | None = None,
    margin_spreads: float | None = None,
    extra: Mapping[str, float] | None = None,
) -> Outcome:
    """The outcome of a variant from the score of every held-out case, split by split.

    Args:
        variant: The variant, as the scenario states it.
        scores: The plan's score of each case, one array per split.
        baseline_scores: The baseline's score of the same cases.
        passed: Whether the scenario's other limits hold.
        skill_above: The skill over all the cases has to be above this, when given.
        margin_spreads: The margin over luck of `wins`, read only with ``skill_above``.
        extra: Other numbers to keep.

    Examples:
        >>> plan, base = [np.array([1.0]), np.array([3.0])], [np.array([2.0])] * 2
        >>> outcome = score_splits({"id": "a", "expect": "fail"}, plan, base, False)
        >>> outcome.skill, outcome.split_skills
        (0.0, (0.5, -0.5))
    """
    pairs = zip(scores, baseline_scores, strict=True)
    split_skills = tuple(1.0 - float(np.mean(s) / np.mean(b)) for s, b in pairs)
    outcome = Outcome(
        variant["id"],
        variant["expect"],
        float(np.mean(np.concatenate(scores))),
        float(np.mean(np.concatenate(baseline_scores))),
        split_skills,
        passed,
        extra or {},
    )
    if skill_above is None:
        return outcome
    beats = wins(outcome.skill, split_skills, skill_above, margin_spreads)
    return dataclasses.replace(outcome, passed=passed and beats)


def root_mean_squares(
    squares: Sequence[Float[np.ndarray, " case"]],
    baseline_squares: Sequence[Float[np.ndarray, " case"]],
) -> dict[str, float]:
    """The errors behind squared scores, in the units of the values, over every split.

    Examples:
        >>> root_mean_squares([np.array([9.0])], [np.array([16.0])])
        {'rmse': 3.0, 'baseline_rmse': 4.0}
    """
    both = {"rmse": squares, "baseline_rmse": baseline_squares}
    return {k: float(np.sqrt(np.mean(np.concatenate(v)))) for k, v in both.items()}


def feasible_plans(
    knowledge_base: KnowledgeBase, scenario: Entry
) -> list[tuple[str, ...]]:
    """The strategies of every feasible plan for the sentence, best first.

    Raises:
        LookupError: If selection leaves no feasible plan.
    """
    sentence = knowledge_base[scenario["sentence"]]
    _, plans = selection.select_sentence(knowledge_base, sentence)
    feasible = [plan.strategies for plan in plans if plan.feasible]
    if not feasible:
        raise LookupError(f"no feasible plan for {sentence['id']}")
    return feasible


def require_admitted(
    knowledge_base: KnowledgeBase, scenario: Entry, strategy: str
) -> None:
    """Check that selection admits the one strategy a variant names.

    Raises:
        LookupError: If no feasible plan is that strategy alone.
    """
    if (strategy,) not in feasible_plans(knowledge_base, scenario):
        raise LookupError(f"selection does not admit {strategy}")


def require_plan(
    knowledge_base: KnowledgeBase, scenario: Entry, expected: tuple[str, ...]
) -> None:
    """Check that the plan a runner states is the one selection puts first.

    Raises:
        KeyError: If the bench has no notation of the best plan.
    """
    best = feasible_plans(knowledge_base, scenario)[0]
    if best != expected:
        raise KeyError(f"this runner has no notation of {best}")
