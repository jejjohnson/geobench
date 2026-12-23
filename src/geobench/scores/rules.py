"""Candidate rules for when a method passes against its rival, and how one is chosen."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence

import numpy as np


def flatness(sharpness: float) -> float:
    """|ln r|: how far a sharpness ratio is from 1, too flat or too sharp.

    Examples:
        >>> flatness(2.0) == flatness(0.5), flatness(1.0)
        (True, 0.0)
    """
    return abs(math.log(sharpness))


@dataclasses.dataclass(frozen=True)
class Scores:
    """What a rule reads of one method.

    Args:
        error: The mean squared error over all the maps.
        errors_by_year: The same in each held-out year.
        displacement: How far its front is from the true one   [km].
        sharpness: The sharpness ratio; 1 is right.
    """

    error: float
    errors_by_year: tuple[float, ...]
    displacement: float
    sharpness: float

    @property
    def flatness(self) -> float:
        """|ln r|, of its sharpness ratio."""
        return flatness(self.sharpness)


@dataclasses.dataclass(frozen=True)
class Rule:
    """The conditions a rule asks for, all of them or any one."""

    conditions: tuple[str, ...]
    any_will_do: bool = False


def parse_rule(entry: Sequence[str] | Mapping[str, Sequence[str]]) -> Rule:
    """A rule as the config states it: a list, or ``{any: [...]}``.

    Examples:
        >>> parse_rule({"any": ["beats", "sharper"]})
        Rule(conditions=('beats', 'sharper'), any_will_do=True)
    """
    if isinstance(entry, Mapping):
        return Rule(tuple(entry["any"]), any_will_do=True)
    return Rule(tuple(entry))


def beyond_spread(gains: Sequence[float], spreads: float) -> bool:
    """x̄ > k s, with s the standard deviation of the gains between years.

    Examples:
        >>> beyond_spread([0.1, 0.2, 0.1, 0.2], 1.0), beyond_spread([-0.1, 0.2], 1.0)
        (True, False)
    """
    return bool(np.mean(gains) > spreads * np.std(gains, ddof=1))


def conditions_met(
    method: Scores, rival: Scores, guard_share: float, margin_spreads: float
) -> dict[str, bool]:
    """Which conditions a method meets against its rival.

    Args:
        method: The method's scores.
        rival: The rival's.
        guard_share: How much flatter than the rival it may be.
        margin_spreads: How many standard deviations between years the skill has to be.

    Examples:
        >>> flat = Scores(1.0, (1.0, 1.0), 0.0, 0.6)
        >>> sharp = Scores(2.0, (2.0, 2.1), 28.0, 1.0)
        >>> met = conditions_met(flat, sharp, 0.1, 1.0)
        >>> [name for name, holds in met.items() if holds]
        ['beats', 'margin', 'placed']
    """
    pairs = zip(method.errors_by_year, rival.errors_by_year, strict=True)
    skills = [1.0 - error / baseline for error, baseline in pairs]
    return {
        "beats": method.error < rival.error,
        "guard": method.flatness <= rival.flatness + math.log1p(guard_share),
        "margin": beyond_spread(skills, margin_spreads),
        "sharper": method.flatness < rival.flatness,
        "placed": method.displacement <= rival.displacement,
    }


def passes(rule: Rule, met: Mapping[str, bool]) -> bool:
    """Whether a rule lets a method pass, from the conditions it meets.

    Examples:
        >>> passes(Rule(("beats", "guard")), {"beats": True, "guard": False})
        False
    """
    held = [met[name] for name in rule.conditions]
    return any(held) if rule.any_will_do else all(held)


@dataclasses.dataclass(frozen=True)
class RuleRecord:
    """How a rule did on the made-up cases, as shares of the draws.

    Args:
        chance: How often it passes a copy of a method against the other copy.
        right: How often it passes the better answer, one share per case.
        wrong: How often it passes the worse one.
        conditions: How many conditions the rule has.
    """

    chance: float
    right: tuple[float, ...]
    wrong: tuple[float, ...]
    conditions: int


def choose_rule(
    records: Mapping[str, RuleRecord],
    chance_at_most: float,
    wrong_at_most: float,
    tie_within: float,
) -> str | None:
    """The rule that passes the better answer most often, of those that err seldom.

    Algorithm:
        1. Drop the rules that pass a copy, or a worse answer in any case, too often.
        2. Keep those within ``tie_within`` of the best mean share of right answers.
        3. Of these, take the one with the fewest conditions, then the higher share.

    Returns:
        The name of the rule, or None when every one errs too often.

    Examples:
        >>> records = {
        ...     "coin": RuleRecord(0.5, (1.0,), (0.0,), 1),
        ...     "margin": RuleRecord(0.07, (0.90,), (0.0,), 2),
        ...     "both": RuleRecord(0.07, (0.92,), (0.0,), 3),
        ... }
        >>> choose_rule(records, 0.1, 0.1, 0.05), choose_rule(records, 0.01, 0.1, 0.05)
        ('margin', None)
    """
    shares = {
        name: float(np.mean(record.right))
        for name, record in records.items()
        if record.chance <= chance_at_most and max(record.wrong) <= wrong_at_most
    }
    if not shares:
        return None
    best = max(shares.values())
    tied = [name for name, share in shares.items() if share >= best - tie_within]
    return min(tied, key=lambda name: (records[name].conditions, -shares[name]))


def _gains(
    metrics: Mapping[str, float], variant: str, name: str, years: int
) -> list[float]:
    # how much better the method is than its rival in each year, by one score
    def badness(prefix: str, year: int) -> float:
        value = metrics[f"{variant}.{prefix}{name}_split_{year}"]
        return flatness(value) if name == "sharpness_ratio" else value

    span = range(1, years + 1)
    return [badness("baseline_", year) - badness("", year) for year in span]


def disagreements(
    metrics: Mapping[str, float], variant: str, years: int, spreads: float
) -> dict[str, float]:
    """For each diagnostic, in how many years it prefers the other method than the
    squared error does, and whether that is beyond the spread between years.

    Args:
        metrics: The diagnostics, as ``scripts/score_scenario.py`` writes them.
        variant: The variant's id.
        years: How many held-out years there are.
        spreads: How many standard deviations between years count as beyond them.
    """
    whole = f"{variant}.baseline_"
    skip = len(whole)
    names = [
        key[skip:] for key in metrics if key.startswith(whole) and "_split_" not in key
    ]
    by_error = np.sign(_gains(metrics, variant, "rmse", years))
    found = {}
    for name in names:
        if name == "rmse":
            continue
        gains = np.array(_gains(metrics, variant, name, years))
        against = int(np.sum(np.sign(gains) * by_error < 0))
        beyond = beyond_spread((np.sign(gains.mean()) * gains).tolist(), spreads)
        found[f"{name}.years_against"] = float(against)
        found[f"{name}.beyond_spread"] = float(beyond)
    return found
