"""The detection scenario: many scenes with a known source rate, and a rate of "yes".

A yes-or-no answer cannot be scored on one scene. Each variant is run on many
scenes that differ only in their noise, and the share of scenes the test says
"yes" to is compared with a limit: a false-alarm rate when there is no source, a
detection rate when there is one.

The two tests below are plain NumPy notations of ``peak_exceedance_test`` and
``connected_excess_test``. The scene and the retrieval are those of the methane
flux bench.
"""

from __future__ import annotations

import dataclasses
import functools

import einx
import numpy as np
from geokb._src import selection
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Float
from scipy import ndimage, stats

from kbbench._src import methane


KG_PER_H = 1.0 / 3600.0


@dataclasses.dataclass(frozen=True)
class Outcome:
    """Result of running one test on every scene of one variant.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        source_rate: Source rate of the referee, Q   [kg h⁻¹]; zero for empty scenes.
        yes_rate: Share of the scenes the test said "yes" to.
        scenes: Number of scenes.
        passed: Whether ``yes_rate`` is on the right side of the scenario's limit.
    """

    variant: str
    expect: str
    source_rate: float
    yes_rate: float
    scenes: int
    passed: bool

    @property
    def as_expected(self) -> bool:
        """Whether the outcome matches what the scenario expects."""
        return self.passed == (self.expect == "pass")

    @property
    def summary(self) -> str:
        """One line for a report."""
        kind = "false alarms" if self.source_rate == 0.0 else "detections"
        count = round(self.yes_rate * self.scenes)
        return f"{kind} in {count} of {self.scenes} scenes ({self.yes_rate:.1%})"


def background_scores(
    field: Float[np.ndarray, "along cross"],
) -> Float[np.ndarray, "along cross"]:
    """The field in background standard deviations above its median.

    s = (a − median(a)) / σ,  σ = 1.4826 · median(|a − median(a)|)
    """
    centre = np.median(field)
    # σ = 1.4826 · MAD: a scale that a plume in a few cells barely moves
    background_scale = 1.4826 * np.median(np.abs(field - centre))
    # s = (a − median(a)) / σ
    return (field - centre) / background_scale


def peak_exceedance_test(
    field: Float[np.ndarray, "along cross"], false_alarm_rate: float
) -> bool:
    """Whether the largest value is above the threshold for the whole field.

    d = [max_i s_i > z],  z = Φ⁻¹((1 − α)^(1/N))

    Algorithm:
        1. Express the field in background standard deviations.
        2. Set z so that the largest of N independent standard normal values is
           above it with probability α.
        3. Compare the largest value with z.

    Args:
        field: a, the retrieved field.
        false_alarm_rate: α, the share of empty fields that may give "yes".

    Returns:
        The decision d.

    Examples:
        One cell far above the noise is detected; noise alone is not:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> noise = rng.standard_normal((50, 50))
        >>> peak_exceedance_test(noise, 0.01)
        False
        >>> noise[10, 10] = 8.0
        >>> peak_exceedance_test(noise, 0.01)
        True
    """
    scores = background_scores(field)
    # z = Φ⁻¹((1 − α)^(1/N))
    per_cell_level = (1.0 - false_alarm_rate) ** (1.0 / scores.size)
    threshold = stats.norm.ppf(per_cell_level)
    return bool(scores.max() > threshold)


def largest_group_size(field: Float[np.ndarray, "along cross"], k: float) -> int:
    """Number of cells in the largest group of touching cells above k σ.

    max_g |g| over the connected groups g of {i : s_i > k}; cells touch over edges.
    """
    labels, count = ndimage.label(background_scores(field) > k)
    if count == 0:
        return 0
    sizes = np.bincount(einx.id("along cross -> (along cross)", labels))
    # label 0 is the background
    return int(sizes[1:].max())


@functools.cache
def null_size_limit(
    shape: tuple[int, int], k: float, false_alarm_rate: float, draws: int
) -> int:
    """Size the largest group stays at or below in a share 1 − α of noise fields.

    n* = the (1 − α) quantile of max_g |g| over ``draws`` fields of white noise.

    The noise fields have their own fixed seed, apart from the scenes' seeds.
    """
    rng = np.random.default_rng(20261208)
    sizes = [largest_group_size(rng.standard_normal(shape), k) for _ in range(draws)]
    # n* = (1 − α) quantile, rounded up so that the rate is at most α
    return int(np.ceil(np.quantile(sizes, 1.0 - false_alarm_rate)))


def connected_excess_test(
    field: Float[np.ndarray, "along cross"],
    false_alarm_rate: float,
    k: float = 2.0,
    draws: int = 200,
) -> bool:
    """Whether the largest group of cells above k σ is larger than noise makes it.

    d = [max_g |g| > n*]

    Algorithm:
        1. Mark the cells above k background standard deviations.
        2. Find the largest group of marked cells that touch.
        3. Compare its size with n*, the limit from ``draws`` simulated noise fields
           of the same shape.

    Args:
        field: a, the retrieved field.
        false_alarm_rate: α, the share of empty fields that may give "yes".
        k: Threshold in background standard deviations.
        draws: Number S of noise fields behind the limit.

    Returns:
        The decision d.

    Examples:
        A line of twelve cells at three standard deviations is detected, though no
        single cell would pass the peak test:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> field = rng.standard_normal((50, 50))
        >>> connected_excess_test(field, 0.01)
        False
        >>> field[20, 10:22] = 3.0
        >>> connected_excess_test(field, 0.01), peak_exceedance_test(field, 0.01)
        (True, False)
    """
    limit = null_size_limit(field.shape, k, false_alarm_rate, draws)
    return largest_group_size(field, k) > limit


def retrieved_field(
    scenario: Entry, variant: Entry, seed: int
) -> Float[np.ndarray, "along cross"]:
    """One scene of a variant, through the referee, the generator and the retrieval.

    Returns:
        The matched-filter column α̂   [ppm m].
    """
    truth, observations = scenario["truth"], scenario["observations"]
    grid = {**scenario["grid"], **variant.get("grid", {})}
    cell_size = grid["cell_size_m"]
    rng = np.random.default_rng(seed)

    # --- referee ---
    along_index = np.arange(grid["along"]) - grid["source_along"]
    downwind_distance = (along_index + 0.5) * cell_size
    crosswind_offset = (np.arange(grid["cross"]) - grid["cross"] // 2) * cell_size
    true_column_mass = methane.gaussian_plume_column(
        variant["source_rate_kg_per_h"] * KG_PER_H,
        truth["wind_speed_m_per_s"],
        downwind_distance,
        crosswind_offset,
        cell_size,
    )

    # --- generator ---
    factor = methane.ppm_m_to_kg_per_m2(
        truth["air_temperature_K"], truth["air_pressure_Pa"]
    )
    true_column = true_column_mass / factor
    flat_column = einx.id("along cross -> (along cross)", true_column)
    radiance, target = methane.simulate_scene(
        flat_column,
        observations["channels"],
        observations["retrieval_noise_ppm_m"],
        observations["brightness_variation"],
        rng,
    )

    # --- parse: retrieve ---
    valid = np.ones(flat_column.shape[0], dtype=bool)
    flat_amount, _ = methane.matched_filter(radiance, target, valid)
    return einx.id("(along cross) -> along cross", flat_amount, along=grid["along"])


def _decide(strategy: str, settings: Entry, sizes: Entry, field: np.ndarray) -> bool:
    rate = settings["false_alarm_rate"]
    if strategy == "peak_exceedance_test":
        return peak_exceedance_test(field, rate)
    if strategy == "connected_excess_test":
        return connected_excess_test(field, rate, settings["k"], sizes["S"])
    raise KeyError(f"the detection bench has no notation of {strategy}")


def run_variant(
    knowledge_base: KnowledgeBase, scenario: Entry, variant: Entry, strategy: str
) -> Outcome:
    """Run one test on every scene of a variant and compare its rate with the limit.

    The false-alarm rate and the other settings come from the clause's binding of
    the strategy, so the bench runs what the entries declare.
    """
    binding = knowledge_base["detect_plume"]["bindings"][strategy]
    settings, sizes = binding["settings"], binding.get("sizes", {})
    scenes = variant.get("scenes", scenario["observations"]["scenes"])
    decisions = [
        _decide(strategy, settings, sizes, retrieved_field(scenario, variant, seed))
        for seed in range(scenes)
    ]
    yes_rate = float(np.mean(decisions))
    expected = scenario["expected"]
    source_rate = variant["source_rate_kg_per_h"]
    if source_rate == 0.0:
        passed = yes_rate <= expected["false_alarm_rate_at_most"]
    else:
        passed = yes_rate >= expected["detection_rate_at_least"]
    return Outcome(
        variant["id"], variant["expect"], source_rate, yes_rate, scenes, passed
    )


def selected_test(knowledge_base: KnowledgeBase, scenario: Entry) -> str:
    """Detection strategy of the best feasible plan for the scenario's sentence.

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
    """Run every variant of the scenario with the test selection chose."""
    strategy = selected_test(knowledge_base, scenario)
    return [
        run_variant(knowledge_base, scenario, variant, strategy)
        for variant in scenario["variants"]
    ]


def detection_curve(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    strategy: str,
    source_rates: list[float],
    scenes: int = 100,
) -> list[float]:
    """Detection rate of one test at each source rate   [kg h⁻¹].

    This is what a ``measured_by`` record of a detection strategy holds: the
    accuracy no entry could declare.
    """
    rates = []
    for source_rate in source_rates:
        variant = {
            "id": f"curve_{source_rate:g}",
            "source_rate_kg_per_h": source_rate,
            "expect": "pass",
            "scenes": scenes,
        }
        outcome = run_variant(knowledge_base, scenario, variant, strategy)
        rates.append(outcome.yes_rate)
    return rates
