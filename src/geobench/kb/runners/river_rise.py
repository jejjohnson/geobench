"""The scenario on a river gauge: how soon after the water begins to rise an alarm
comes, and at the price of how many false ones."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float, Int

from geobench.core.fields import AlarmedSeries
from geobench.kb.backends.numpy import alarms as steps
from geobench.kb.runners.held_out_years import Outcome, require_admitted, score_splits
from geobench.scores.alarms import hours_lost, match_alarms
from geobench.worlds.observers.rivers import (
    GaugeRecord,
    Rises,
    count_jumps,
    find_rises,
    parts_by_rises,
)


Marks = Bool[np.ndarray, " time"]
Level = Float[np.ndarray, " time"]
# the alarms of a rule at one of its settings
Rule = Callable[[float], Marks]

# a median of absolute departures times this is the standard deviation of a bell curve
_MEDIAN_TO_SPREAD = 1.4826


@dataclasses.dataclass(frozen=True)
class Exam:
    """What alarms are judged by: the rises, and the hours when an alarm is false.

    Args:
        hours: The time of each reading   [h].
        rises: The rises that count.
        judged: The readings at which an alarm is a false one.
        early: How long before the start an alarm still counts for the rise   [h].
        missed: What a rise with no alarm costs, and the most a late one does   [h].
        false_alarm: What a false alarm costs   [h].
        of_time: The part each reading is in.
        of_rise: The part each rise is in.
    """

    hours: Float[np.ndarray, " time"]
    rises: Rises
    judged: Marks
    early: float
    missed: float
    false_alarm: float
    of_time: Int[np.ndarray, " time"]
    of_rise: Int[np.ndarray, " rise"]

    def delays(self, alarms: Marks) -> Float[np.ndarray, " rise"]:
        """How long after each rise's start the first alarm came, NaN if none did   [h].

        An alarm up to ``early`` before the start counts as no delay, and one after the
        crest does not count.
        """
        ends = self.rises.starts, self.rises.crests
        return match_alarms(self.hours, alarms, *ends, self.early)[1]

    def hours_lost(self, alarms: Marks, part: int) -> Float[np.ndarray, " rise"]:
        """What each rise of a part cost, with its share of the false alarms   [h]."""
        delays = self.delays(alarms)[self.of_rise == part]
        false = int(np.sum(alarms & self.judged & (self.of_time == part)))
        return hours_lost(delays, false, self.missed, self.false_alarm)

    def without(self, part: int) -> Exam:
        """The same exam with the readings of a part taken out of the record."""
        kept = self.of_time != part
        return dataclasses.replace(
            self,
            hours=self.hours[kept],
            judged=self.judged[kept],
            of_time=self.of_time[kept],
        )

    def total_lost(self, alarms: Marks, parts: Sequence[int]) -> float:
        """The hours lost over every rise of these parts   [h]."""
        return sum(float(np.sum(self.hours_lost(alarms, part))) for part in parts)


def _near(
    hours: Float[np.ndarray, " time"], rises: Rises, before: float, after: float
) -> Marks:
    # the readings from some time before each start to some time after its crest
    from_start = hours >= rises.starts[:, None] - before
    to_crest = hours <= rises.crests[:, None] + after
    return np.any(from_start & to_crest, axis=0)


def _set_exam(
    gauge: GaugeRecord, setting: Entry, parts: int
) -> tuple[Exam, Marks, Rises]:
    truth, score = setting["truth"], setting["score"]
    rises = find_rises(
        gauge,
        smoothed_over=truth["smoothed_over_readings"],
        least_rise=truth["least_rise_m"],
        least_fall=truth["least_fall_share"] * truth["least_rise_m"],
        start_share=truth["start_share"],
    )
    near = _near(gauge.hours, rises, score["early_h"], score["flood_passes_h"])
    counts = rises.where(
        (rises.longest_gaps <= truth["longest_gap_h"])
        & (rises.crests - rises.starts <= truth["longest_rise_h"])
    )
    settled = gauge.since_gap(truth["longest_gap_h"]) >= score["after_gap_h"]
    of_time, of_rise = parts_by_rises(gauge.hours, counts, parts)
    exam = Exam(
        gauge.hours,
        counts,
        ~near & settled,
        score["early_h"],
        score["missed_h"],
        score["false_alarm_h"],
        of_time,
        of_rise,
    )
    return exam, near, rises


def tuned(
    rule: Rule, settings: Sequence[float], cost: Callable[[Marks], float]
) -> float:
    """The setting whose alarms cost least, the middle one of those that tie.

    Examples:
        >>> tuned(lambda s: np.array([s > 2, s > 4]), [1, 2, 3, 4, 5], np.sum)
        1
        >>> tuned(lambda s: np.array([s < 3]), [1, 2, 3, 4, 5], np.sum)
        4
    """
    costs = np.array([cost(rule(setting)) for setting in settings])
    best = np.flatnonzero(costs == np.min(costs))
    return settings[int(best[(best.size - 1) // 2])]


def _grid(grid: Entry) -> list[float]:
    make = np.geomspace if grid.get("spaced") == "by_a_factor" else np.linspace
    return make(grid["from"], grid["to"], grid["count"]).tolist()


def _alarms_and_delays(exam: Exam, alarms: Marks, prefix: str) -> dict[str, float]:
    delays = exam.delays(alarms)
    caught = np.isfinite(delays)
    climb = exam.rises.crests - exam.rises.starts
    # nothing to average when no rise was caught
    some = {
        f"{prefix}delay_h": float(np.mean(delays[caught])) if caught.any() else 0.0,
        f"{prefix}warning_h": float(np.mean((climb - delays)[caught]))
        if caught.any()
        else 0.0,
    }
    return {
        f"{prefix}caught": float(np.sum(caught)),
        f"{prefix}false_alarms": float(np.sum(alarms & exam.judged)),
        **some,
    }


@dataclasses.dataclass(frozen=True)
class _Rules:
    # the rules on one stretch of readings; `usual` and `spread` are what was learnt of
    # the river, and `usual` is None for a usual level that moves
    hours: Level
    levels: Level
    before: Level
    usual: float | None
    spread: float
    slack: float
    rest: float

    @property
    def level(self) -> Level:
        """The usual level at each reading."""
        return (
            self.before if self.usual is None else np.full_like(self.before, self.usual)
        )

    def cusum(self, limit: float) -> Marks:
        standardised = (self.levels - self.level) / self.spread
        return steps.cusum_change_point(
            self.hours, standardised, self.slack, limit, self.rest
        )

    def fixed_level(self, height: float) -> Marks:
        return steps.level_crossings(self.hours, self.levels, height, self.rest)

    def set_rise(self, height: float) -> Marks:
        above = self.levels - self.before
        return steps.level_crossings(self.hours, above, height, self.rest)

    def silence(self, _: float) -> Marks:
        return np.zeros(self.hours.size, dtype=bool)


def _confirmed(levels: Level) -> Level:
    # a reading counts once the next is as high, so an echo of one reading is lost
    return np.minimum(levels, np.append(levels[:1], levels[:-1]))


def _run_part(
    held: int,
    gauge: GaugeRecord,
    exam: Exam,
    near: Marks,
    usual: Entry,
    scenario: Entry,
    variant: Entry,
    rest: float,
    slack: float,
) -> tuple[Level, tuple[Marks, Marks], tuple[float, float]]:
    # the usual level, the alarms of the method and its rival over the whole record, and
    # the setting of each, all chosen on a record without the part held out
    hours, kept = gauge.hours, exam.of_time != held
    read = _confirmed if variant.get("confirmed") else np.asarray
    # read after the cut, so that no level held out reaches the readings learnt from
    levels, known = read(gauge.levels), read(gauge.levels[kept])
    window = usual["window_h"], usual["at_least"]
    quiet = ~near[kept]
    before = steps.previous_median(hours[kept], known, *window)
    fixed = None if usual["moves"] else float(np.median(known[quiet]))
    others = _Rules(hours[kept], known, before, fixed, np.nan, slack, rest)
    # σ₀ from the quiet hours, the sensor's lowest value left out: it says nothing of
    # how much the water moves
    seen = quiet & (known > gauge.lowest) & np.isfinite(others.level)
    spread = _MEDIAN_TO_SPREAD * np.median(np.abs(known - others.level)[seen])
    others = dataclasses.replace(others, spread=float(spread))

    without = exam.without(held)
    parts = [part for part in range(scenario["parts"]) if part != held]

    def cost(alarms: Marks) -> float:
        return without.total_lost(alarms, parts)

    limit = variant.get("limit") or tuned(others.cusum, _grid(scenario["limits"]), cost)
    name = variant.get("rival", "fixed_level")
    height = tuned(getattr(others, name), _grid(scenario["rivals"][name]), cost)
    # the settings are run on every reading, as an alarm at the river would be
    before = steps.previous_median(hours, levels, *window)
    rules = dataclasses.replace(others, hours=hours, levels=levels, before=before)
    raised = rules.cusum(limit), getattr(rules, name)(height)
    return rules.level, raised, (limit, height)


def run_rise(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    gauges: Mapping[str, GaugeRecord],
    keep: Callable[[str, AlarmedSeries], None] | None = None,
) -> list[Outcome]:
    """Raise an alarm when the river begins to rise, and count the hours lost.

    The record is cut into parts with about as many rises each. On each part in turn,
    the rules are run with the settings that lost the fewest hours on the other parts.
    The rival is an alarm at a fixed level, unless the variant names another.

    Args:
        knowledge_base: Its entries.
        scenario: The scenario.
        gauges: The gauges by the names the scenario gives them.
        keep: Where a variant marked ``save_fields`` leaves its alarms.

    Raises:
        LookupError: If a variant names a strategy that selection does not admit.
    """
    slack = knowledge_base["cusum_change_point"]["settings"]["slack"]
    expected, parts = scenario["expected"], scenario["parts"]
    outcomes = []
    for variant in scenario["variants"]:
        require_admitted(knowledge_base, scenario, variant["strategy"])
        gauge = gauges[variant.get("gauge", scenario["gauge"])]
        # a variant changes numbers of the truth, the score or the usual level
        setting = {
            block: scenario[block] | variant.get(block, {})
            for block in ("truth", "score", "usual")
        }
        exam, near, rises = _set_exam(gauge, setting, parts)
        alarms, rival_alarms = np.zeros((2, gauge.hours.size), dtype=bool)
        compared_with = np.empty(gauge.hours.size)
        chosen, scores, rival_scores = [], [], []
        for held in range(parts):
            level, raised, settings = _run_part(
                held,
                gauge,
                exam,
                near,
                setting["usual"],
                scenario,
                variant,
                setting["score"]["rest_h"],
                slack,
            )
            here = exam.of_time == held
            alarms[here], rival_alarms[here] = raised[0][here], raised[1][here]
            compared_with[here] = level[here]
            chosen.append(settings)
            scores.append(exam.hours_lost(alarms, held))
            rival_scores.append(exam.hours_lost(rival_alarms, held))
        limits, heights = zip(*chosen, strict=True)
        extra = {"rises": float(exam.rises.starts.size)}
        extra |= {"rises_left_out": float(rises.starts.size) - extra["rises"]}
        truth = setting["truth"]
        jumps, fell_back = count_jumps(
            gauge.levels, truth["least_jump_m"], truth["most_readings_of_an_echo"]
        )
        extra |= {"jumps": float(jumps), "jumps_that_fell_back": float(fell_back)}
        extra |= _alarms_and_delays(exam, alarms, "")
        extra |= _alarms_and_delays(exam, rival_alarms, "rival_")
        extra |= {"limit_min": min(limits), "limit_max": max(limits)}
        extra |= {"rival_min": min(heights), "rival_max": max(heights)}
        if keep and variant.get("save_fields"):
            keep(
                variant["id"],
                AlarmedSeries(
                    seconds=np.round(gauge.hours * 3600.0).astype(int),
                    splits=exam.of_time + 1,
                    levels=gauge.levels,
                    usual=compared_with,
                    rising=_near(gauge.hours, exam.rises, 0.0, 0.0),
                    judged=exam.judged,
                    alarms=alarms,
                    rival_alarms=rival_alarms,
                ),
            )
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
