"""The scenarios on sections of sea level that a filter maps from a few visits a cycle:
the noise it learns from its own misfits, and the boxes it chooses to visit."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float, Int

from geobench.core.fields import MappedSections
from geobench.kb.backends.libraries.cycling import noise_from_misfits
from geobench.kb.backends.numpy import cycling, fields
from geobench.kb.runners.held_out_years import (
    Outcome,
    require_plan,
    root_mean_squares,
    score_splits,
    splits,
)
from geobench.worlds.observers.gridded import DailyMaps


CM_PER_M = 100.0
Noise = Float[np.ndarray, "run cell"]
# takes the maps of a variant, to be scored again
Keep = Callable[[str, MappedSections], None]


def section_boxes(maps: DailyMaps, cells_per_box: int) -> np.ndarray:
    """The mean height of each box of each section, a column of the maps   [cm].

    The few missing values are filled by a line in time.

    Returns:
        An array of (section, time, box), the boxes from south to north.
    """
    count = maps.dates.size
    whole = fields.without_gaps(maps.values)
    grouped = whole.reshape(count, -1, cells_per_box, maps.longitudes.size)
    return CM_PER_M * np.moveaxis(grouped.mean(axis=2), 2, 0)


@dataclasses.dataclass(frozen=True)
class Runs:
    """Every section, in every split and repeat, as one run of the filter each.

    Args:
        truth: The height of each box, about the model's mean   [cm].
        readable: What a visit would read in it, with its error   [cm].
        past: The cycles before the year held out.
        held: The cycles of that year.
        rota: The boxes of the fixed round.
        split: Which split each run belongs to.
    """

    truth: Float[np.ndarray, "run time cell"]
    readable: Float[np.ndarray, "run time cell"]
    past: Bool[np.ndarray, "run time"]
    held: Bool[np.ndarray, "run time"]
    rota: Int[np.ndarray, "run time visit"]
    split: Int[np.ndarray, " run"]

    @property
    def read_on_rota(self) -> Float[np.ndarray, "run time visit"]:
        """y, the readings the fixed round brings home   [cm]."""
        return np.take_along_axis(self.readable, self.rota, axis=2)


def lay_out(scenario: Entry, maps: DailyMaps) -> Runs:
    """One run for each split, repeat and section, in that order."""
    heights = section_boxes(maps, scenario["cells_per_box"])
    truth = heights - scenario["model"]["mean_cm"]
    _, cycles, cells = truth.shape
    repeats = range(scenario["repeats"])
    readable, rotas = [], []
    for repeat in repeats:
        rng = np.random.default_rng([scenario["seed"], repeat])
        readable.append(
            truth + scenario["reading_error_cm"] * rng.normal(size=truth.shape)
        )
        start = int(rng.integers(cells))
        one = cycling.rota(
            cycles, scenario["visits"], cells, scenario["rota_step"], start
        )
        rotas.append(np.broadcast_to(one, (len(truth), *one.shape)))
    each = splits(scenario)
    runs = len(repeats) * len(truth)
    return Runs(
        np.tile(truth, (len(each) * len(repeats), 1, 1)),
        np.tile(np.concatenate(readable), (len(each), 1, 1)),
        np.repeat([one.before(maps.years) for one in each], runs, axis=0),
        np.repeat([one.held_out(maps.years) for one in each], runs, axis=0),
        np.tile(np.concatenate(rotas), (len(each), 1, 1)),
        np.repeat(np.arange(len(each)), runs),
    )


class Laboratory:
    """The filter of a scenario, and the ways to set the noise of its boxes."""

    def __init__(self, scenario: Entry, maps: DailyMaps):
        self.scenario = scenario
        self.maps = maps
        self.runs = lay_out(scenario, maps)
        self.cells = self.runs.truth.shape[2]
        given = scenario["model"]
        self.correlation = cycling.nearby_correlation(
            self.cells, given["noise_reaches_boxes"], given["jitter"]
        )
        # variants that share a noise share the work
        self.learned = functools.cache(self._learned)
        self._sizes = functools.cache(self._scored_sizes)

    def model(self, memory: float) -> cycling.SectionModel:
        """The filter's model, with a memory of its own."""
        return cycling.SectionModel(
            memory, self.correlation, self.scenario["reading_error_cm"] ** 2
        )

    def start(self, size: Float[np.ndarray, " run"]) -> cycling.Covariances:
        """The covariance noise of one size settles to when nothing is read:
        σ₀² C / (1 − φ²), with the memory the scenario gives   [cm²]."""
        settled = size**2 / (1.0 - self.scenario["model"]["memory"] ** 2)
        return settled[:, None, None] * self.correlation

    def on_the_rota(self, t: int, _: cycling.Covariances) -> cycling.Boxes:
        """The policy that looks at nothing."""
        return self.runs.rota[:, t]

    def cycle(
        self, noise: Noise, memory: float, policy: cycling.Policy | None = None
    ) -> cycling.Cycled:
        """The filter over the whole record, on the rota unless a policy is given."""
        return cycling.cycle_filter(
            self.runs.readable,
            noise,
            # the start is years before any cycle that is scored
            self.start(np.sqrt(np.mean(noise**2, axis=1))),
            self.model(memory),
            policy or self.on_the_rota,
        )

    # --- the noise of each box, by what it is learned from ---

    def _scored_sizes(self, memory: float) -> tuple[np.ndarray, np.ndarray]:
        # each size's surprise and reported variance over the past, (size, run)
        surprises, reported = [], []
        for size in self.scenario["sizes_cm"]:
            found = self.cycle(
                np.full((len(self.runs.split), self.cells), size), memory
            )
            surprises.append(np.sum(found.surprise, axis=1, where=self.runs.past))
            bars = found.variance.mean(axis=2)
            reported.append(np.mean(bars, axis=1, where=self.runs.past))
        return np.array(surprises), np.array(reported)

    def one_size(self, memory: float, by_error_bars: bool = False) -> Noise:
        """The one size under which the past readings were most probable, or, by its
        own error bars, the one that made them smallest   [cm]."""
        sizes = np.array(self.scenario["sizes_cm"], dtype=float)
        best = np.argmin(self._sizes(memory)[int(by_error_bars)], axis=0)
        return np.repeat(sizes[best][:, None], self.cells, axis=1)

    def _learned(
        self, memory: float, first_guess: float | None, cycles: int | None
    ) -> Noise:
        guess = self.one_size(memory)[:, 0]
        if first_guess is not None:
            guess = np.full(len(guess), first_guess)
        past = self.runs.past
        if cycles is not None:
            # only the last ones before the year held out
            to_come = np.cumsum(past[:, ::-1], axis=1)[:, ::-1]
            past = past & (to_come <= cycles)
        prior, search = self.scenario["noise_prior"], self.scenario["search"]
        alike = cycling.nearby_correlation(self.cells, prior["alike_over_boxes"])
        spread = prior["spread"] ** 2 * alike + prior["own"] ** 2 * np.eye(self.cells)
        return noise_from_misfits(
            self.runs.read_on_rota,
            self.runs.rota,
            past,
            self.model(memory),
            np.linalg.inv(spread),
            self.start(guess),
            guess,
            **search,
        )

    def spread_of_readings(self) -> Noise:
        """√(1 − φ²) times the standard deviation of the past readings of a box: the
        noise that keeps up that spread. The reading error stays in it: it adds 3 % to
        a box whose spread is four times as large   [cm]."""
        runs = self.runs
        read = np.zeros(runs.readable.shape, bool)
        np.put_along_axis(read, runs.rota, True, axis=2)
        read &= runs.past[:, :, None]
        spread = np.std(runs.readable, axis=1, where=read, ddof=1)
        return np.sqrt(1.0 - self.scenario["model"]["memory"] ** 2) * spread

    def of_full_maps(self) -> Noise:
        """√(mean (x_t − φ x_{t−1})²) over the past maps, every box seen   [cm]."""
        memory = self.scenario["model"]["memory"]
        new = self.runs.truth[:, 1:] - memory * self.runs.truth[:, :-1]
        past = self.runs.past[:, 1:, None]
        return np.sqrt(np.mean(new**2, axis=1, where=past))

    # --- the scores ---

    def squares(self, found: cycling.Cycled) -> list[Float[np.ndarray, " case"]]:
        """(μ − x)² of every box and cycle held out, split by split   [cm²]."""
        errors = (found.mean - self.runs.truth) ** 2
        return self.by_split(errors)

    def by_split(self, values: np.ndarray) -> list[np.ndarray]:
        """The held-out cycles of some values of every run, split by split."""
        return [
            values[of][self.runs.held[of]].ravel()
            for of in (self.runs.split == s for s in np.unique(self.runs.split))
        ]

    def held_sections(self, values: np.ndarray) -> np.ndarray:
        """The cycles held out of some values of every run, one split after the other,
        as an array of (try, section, time, box)."""
        shape = self.scenario["repeats"], self.maps.longitudes.size
        parts = []
        for split in np.unique(self.runs.split):
            of = self.runs.split == split
            held = self.runs.held[of][0]
            parts.append(values[of][:, held].reshape(*shape, held.sum(), self.cells))
        return np.concatenate(parts, axis=2)

    def mapped(self, plan: cycling.Cycled, rival: cycling.Cycled) -> MappedSections:
        """The maps of the held-out years, of the plan and of its rival   [cm]."""
        mean = self.scenario["model"]["mean_cm"]

        def visited(found: cycling.Cycled) -> np.ndarray:
            read = np.zeros(self.runs.truth.shape, bool)
            np.put_along_axis(read, found.boxes, True, axis=2)
            return self.held_sections(read)

        held = [
            np.flatnonzero(self.runs.held[self.runs.split == split][0])
            for split in np.unique(self.runs.split)
        ]
        cells = self.scenario["cells_per_box"]
        return MappedSections(
            days=self.maps.dates[np.concatenate(held)],
            splits=np.repeat(np.arange(len(held)) + 1, [len(one) for one in held]),
            longitudes=self.maps.longitudes,
            latitudes=self.maps.latitudes.reshape(-1, cells).mean(axis=1),
            prediction=mean + self.held_sections(plan.mean),
            spread=np.sqrt(self.held_sections(plan.variance)),
            visited=visited(plan),
            rival=mean + self.held_sections(rival.mean),
            rival_spread=np.sqrt(self.held_sections(rival.variance)),
            rival_visited=visited(rival),
            reference=mean + self.held_sections(self.runs.truth)[0],
        )

    def outcome(
        self,
        variant: Entry,
        plan: cycling.Cycled,
        rival: cycling.Cycled,
        extra: dict[str, float],
    ) -> Outcome:
        """The plan's map against the rival's."""
        ours, theirs = self.squares(plan), self.squares(rival)
        limits = self.scenario["expected"]
        # what the filter says its error is
        reported = np.sqrt(np.concatenate(self.by_split(plan.variance)).mean())
        return score_splits(
            variant,
            ours,
            theirs,
            skill_above=limits["skill_above"],
            margin_spreads=limits["margin_spreads"],
            extra={
                **root_mean_squares(ours, theirs),
                "reported_rmse": float(reported),
                **extra,
            },
        )


def run_noise(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    maps: DailyMaps,
    keep: Keep | None = None,
) -> list[Outcome]:
    """Map the held-out years with the noise learned from the years before, and with the
    rival's.

    Args:
        knowledge_base: The entries.
        scenario: The scenario.
        maps: The sections, one a column   [m].
        keep: Takes the maps of each variant marked ``save_fields``.
    """
    require_plan(knowledge_base, scenario, ("noise_from_misfits",))
    lab = Laboratory(scenario, maps)
    measured = lab.of_full_maps()
    outcomes = []
    for variant in scenario["variants"]:
        memory = variant.get("memory", scenario["model"]["memory"])
        if variant.get("noise") == "smallest_error_bars":
            noise = lab.one_size(memory, by_error_bars=True)
        else:
            noise = lab.learned(
                memory, variant.get("first_guess_cm"), variant.get("learned_cycles")
            )
        rivals = {
            "one_size": functools.partial(lab.one_size, memory),
            "spread_of_readings": lab.spread_of_readings,
            "full_maps": lab.of_full_maps,
        }
        rival = rivals[variant.get("rival", "one_size")]()
        extra = {
            "smallest_noise": float(noise.min(axis=1).mean()),
            "largest_noise": float(noise.max(axis=1).mean()),
            # by what factor it is typically off the noise of the full maps
            "noise_off_by": float(
                np.exp(np.sqrt(np.mean(np.log(noise / measured) ** 2)))
            ),
            "baseline_noise_off_by": float(
                np.exp(np.sqrt(np.mean(np.log(rival / measured) ** 2)))
            ),
        }
        plan, beside = lab.cycle(noise, memory), lab.cycle(rival, memory)
        if keep and variant.get("save_fields"):
            keep(variant["id"], lab.mapped(plan, beside))
        outcomes.append(lab.outcome(variant, plan, beside, extra))
    return outcomes


def run_visits(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    maps: DailyMaps,
    keep: Keep | None = None,
) -> list[Outcome]:
    """Map the held-out years from the visits the filter chooses, and from the rival's.

    Args:
        knowledge_base: The entries.
        scenario: The scenario.
        maps: The sections, one a column   [m].
        keep: Takes the maps of each variant marked ``save_fields``.
    """
    require_plan(knowledge_base, scenario, ("visits_that_shrink_the_error",))
    lab = Laboratory(scenario, maps)
    runs, visits = lab.runs, scenario["visits"]
    memory = scenario["model"]["memory"]
    reading_variance = scenario["reading_error_cm"] ** 2

    def chosen_by(rule) -> cycling.Policy:
        def policy(t: int, covariance: cycling.Covariances) -> cycling.Boxes:
            boxes = runs.rota[:, t].copy()
            for run in np.flatnonzero(runs.held[:, t]):
                chosen = rule(covariance[run], visits, reading_variance)
                boxes[run] = np.flatnonzero(chosen)
            return boxes

        return policy

    def round_of(boxes: Int[np.ndarray, "run some"], step: int) -> cycling.Policy:
        # a round over some of the boxes, in the held-out year alone
        turns = cycling.rota(runs.truth.shape[1], visits, boxes.shape[1], step)

        def policy(t: int, _: cycling.Covariances) -> cycling.Boxes:
            return np.where(runs.held[:, t, None], boxes[:, turns[t]], runs.rota[:, t])

        return policy

    shrinks_the_error = chosen_by(cycling.visits_that_shrink_the_error)
    learned = lab.learned(memory, None, None)
    noises = {
        "learned": learned,
        "one_size": lab.one_size(memory),
        "turned_round": learned[:, ::-1],
        "full_maps": lab.of_full_maps(),
    }
    outcomes = []
    for variant in scenario["variants"]:
        noise = noises[variant.get("noise", "learned")]
        # the plan and its rival run the same filter, unless the variant is about it
        rival_noise = noises[
            variant.get("rival_noise", variant.get("noise", "learned"))
        ]
        # the boxes with the most noise, from south to north
        noisy = np.sort(
            np.argsort(-noise, axis=1)[:, : scenario["noisy_boxes"]], axis=1
        )
        # each run's line of boxes, from the one its rota starts at
        line = (runs.rota[:, 0, :1] + np.arange(lab.cells)) % lab.cells
        step = variant.get("rival_rota_step", scenario["rota_step"])
        rivals = {
            "rota": lab.on_the_rota,
            "another_rota": round_of(line, step),
            "rota_of_the_noisy_boxes": round_of(noisy, step),
            "largest_error_bar": chosen_by(cycling.largest_error_bars),
            "same_rule": shrinks_the_error,
        }
        plan = lab.cycle(noise, memory, shrinks_the_error)
        rival = lab.cycle(rival_noise, memory, rivals[variant.get("rival", "rota")])
        if keep and variant.get("save_fields"):
            keep(variant["id"], lab.mapped(plan, rival))
        # the misfit where it looked, and over the whole section
        misfits = (plan.forecast - runs.truth) ** 2
        there = np.take_along_axis(misfits, plan.boxes, axis=2)
        counts = np.zeros(runs.truth.shape, bool)
        np.put_along_axis(counts, plan.boxes, True, axis=2)
        counts &= runs.held[:, :, None]
        per_box = np.sort(counts.sum(axis=1), axis=1)[:, ::-1]
        shares = per_box / per_box.sum(axis=1, keepdims=True)
        extra = {
            "misfit_where_it_looked": float(
                np.sqrt(np.concatenate(lab.by_split(there)).mean())
            ),
            "misfit_everywhere": float(
                np.sqrt(np.concatenate(lab.by_split(misfits)).mean())
            ),
            # the visits that went to the half of the boxes visited most
            "share_to_the_busy_half": float(shares[:, : lab.cells // 2].sum(1).mean()),
            "boxes_never_visited": float(np.mean(np.sum(shares == 0.0, axis=1))),
        }
        outcomes.append(lab.outcome(variant, plan, rival, extra))
    return outcomes
