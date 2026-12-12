"""The detector-comparison scenario: two plume tests run on the same labelled scenes,
and how often a paired test says the new one is right more often.

The scenes are a pool simulated once; each study draws the sentence's number of scenes
from it, so that many studies cost no new scenes.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool

from geobench.kb.backends.numpy import statistics
from geobench.kb.runners import plume_detection


@dataclasses.dataclass(frozen=True)
class Pool:
    """Which test was right on each scene of the pool.

    Args:
        new_right: Whether the new test was right on each scene.
        old_right: Whether the old test was right on each scene.
        new_rerun_right: Whether the new test was right on a second retrieval of each
            scene, with independent noise: a detector exactly as good as the new one.
    """

    new_right: Bool[np.ndarray, " scene"]
    old_right: Bool[np.ndarray, " scene"]
    new_rerun_right: Bool[np.ndarray, " scene"]


@dataclasses.dataclass(frozen=True)
class Outcome:
    """How often a comparison says the first detector is better, over many studies.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        better_rate: Share of the studies in which the test said the first detector
            is right more often.
        studies: Number of studies.
        passed: Whether ``better_rate`` is on the right side of the variant's limit.
    """

    variant: str
    expect: str
    better_rate: float
    studies: int
    passed: bool

    @property
    def as_expected(self) -> bool:
        """Whether the outcome matches what the scenario expects."""
        return self.passed == (self.expect == "pass")

    @property
    def summary(self) -> str:
        """One line for a report."""
        return f"said 'better' in {self.better_rate:.1%} of {self.studies} studies"

    def scores(self) -> dict[str, float]:
        """The outcome's numbers, for the run's metrics file."""
        return {"better_rate": self.better_rate, "studies": float(self.studies)}


def scene_pool(knowledge_base: KnowledgeBase, scenario: Entry) -> Pool:
    """Simulate the pool once: half the scenes with a source, half without.

    Scene k uses the seed ``seed + k`` and its second retrieval ``rerun_seed + k``.
    """
    pool = scenario["pool"]
    detectors = scenario["detectors"]
    rng = np.random.default_rng(pool["seed"])
    count = pool["scenes"]
    low, high = np.log(pool["rate_kg_per_h"])
    # half the scenes hold a source, log Q ~ U(log Q_min, log Q_max)
    has_source = np.arange(count) < count // 2
    rates = np.where(has_source, np.exp(rng.uniform(low, high, count)), 0.0)
    new_right = np.zeros(count, dtype=bool)
    old_right = np.zeros(count, dtype=bool)
    rerun_right = np.zeros(count, dtype=bool)
    for index in range(count):
        source = {"source_rate_kg_per_h": float(rates[index])}
        field = plume_detection.retrieved_field(scenario, source, pool["seed"] + index)
        again = plume_detection.retrieved_field(
            scenario, source, pool["rerun_seed"] + index
        )
        truth = bool(has_source[index])
        new_says = plume_detection.decide(knowledge_base, detectors["new"], field)
        old_says = plume_detection.decide(knowledge_base, detectors["old"], field)
        rerun_says = plume_detection.decide(knowledge_base, detectors["new"], again)
        new_right[index] = new_says == truth
        old_right[index] = old_says == truth
        rerun_right[index] = rerun_says == truth
    return Pool(new_right, old_right, rerun_right)


def says_better(
    knowledge_base: KnowledgeBase,
    strategy: str,
    first_right: Bool[np.ndarray, " scene"],
    second_right: Bool[np.ndarray, " scene"],
) -> bool:
    """Whether a test says the first detector is right more often, with the settings
    the strategy declares.

    Raises:
        KeyError: If the bench has no notation of the test.
    """
    settings = knowledge_base[strategy]["settings"]
    significance = settings["significance"]
    if strategy == "mcnemar_test":
        correction = settings["continuity_correction"]
        return statistics.mcnemar_test(
            first_right, second_right, significance, correction
        )
    if strategy == "two_proportion_z_test":
        return statistics.two_proportion_z_test(first_right, second_right, significance)
    raise KeyError(f"the comparison bench has no notation of {strategy}")


def better_rate(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    strategy: str,
    pair: tuple[Bool[np.ndarray, " scene"], Bool[np.ndarray, " scene"]],
    scenes: int,
) -> float:
    """The share of studies, each of ``scenes`` scenes drawn from the pool, in which
    the test says the first of the pair is better.
    """
    studies = scenario["studies"]
    rng = np.random.default_rng(studies["seed"])
    first, second = pair
    said = 0
    for _ in range(studies["count"]):
        picked = rng.integers(0, first.size, scenes)
        said += says_better(knowledge_base, strategy, first[picked], second[picked])
    return said / studies["count"]


def _pair(pool: Pool, comparison: str) -> tuple[np.ndarray, np.ndarray]:
    # the new test against the old one, or against itself on independent noise
    if comparison == "new_against_old":
        return pool.new_right, pool.old_right
    if comparison == "new_against_its_rerun":
        return pool.new_rerun_right, pool.new_right
    raise KeyError(f"no comparison {comparison!r}")


def selected_comparison(knowledge_base: KnowledgeBase, scenario: Entry) -> str:
    """The test of the best feasible plan for the sentence.

    Raises:
        LookupError: If selection leaves no feasible plan.
    """
    sentence = knowledge_base[scenario["sentence"]]
    _, plans = selection.select_sentence(knowledge_base, sentence)
    feasible = [plan for plan in plans if plan.feasible]
    if not feasible:
        raise LookupError(f"no feasible plan for {sentence['id']}")
    return feasible[0].strategies[-1]


def run_scenario(knowledge_base: KnowledgeBase, scenario: Entry) -> list[Outcome]:
    """Compare the detectors in every variant with the test selection chose."""
    strategy = selected_comparison(knowledge_base, scenario)
    pool = scene_pool(knowledge_base, scenario)
    default_scenes = knowledge_base[scenario["sentence"]]["sizes"]["S"]
    outcomes = []
    for variant in scenario["variants"]:
        scenes = variant.get("scenes", default_scenes)
        pair = _pair(pool, variant["comparison"])
        rate = better_rate(knowledge_base, scenario, strategy, pair, scenes)
        if "better_rate_at_least" in variant:
            passed = rate >= variant["better_rate_at_least"]
        else:
            passed = rate <= variant["better_rate_at_most"]
        studies = scenario["studies"]["count"]
        outcomes.append(
            Outcome(variant["id"], variant["expect"], rate, studies, passed)
        )
    return outcomes


def measure_tests(
    knowledge_base: KnowledgeBase, scenario: Entry
) -> dict[str, dict[str, float]]:
    """Each measured test's power (new against old) and false rate (new against its
    rerun), at the sentence's number of scenes.

    This is what the knowledge base reads, through an ``exercised_in`` pointer.
    """
    pool = scene_pool(knowledge_base, scenario)
    scenes = knowledge_base[scenario["sentence"]]["sizes"]["S"]
    found = {}
    for strategy in scenario["measure"]["strategies"]:
        power = better_rate(
            knowledge_base, scenario, strategy, _pair(pool, "new_against_old"), scenes
        )
        false_rate = better_rate(
            knowledge_base,
            scenario,
            strategy,
            _pair(pool, "new_against_its_rerun"),
            scenes,
        )
        found[strategy] = {"power": power, "false_rate": false_rate}
    return found
