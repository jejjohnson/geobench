"""The scenarios on the plumes seen from aircraft: which of them come from the same
source, and how big the large leaks are."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Protocol

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float, Int
from scipy import cluster, spatial

from geobench.kb.backends.numpy import clustering, extremes
from geobench.kb.runners.held_out_years import Outcome, require_plan, score_splits, wins
from geobench.worlds.observers.plumes import PlumeTable


Positions = Float[np.ndarray, "plume coord"]
Labels = Int[np.ndarray, " plume"]
Marks = Bool[np.ndarray, " plume"]
Group = Callable[[Positions], Labels]


class Placed(Protocol):
    """Rows that name their source and say where it is."""

    @property
    def sources(self) -> np.ndarray: ...

    @property
    def longitudes(self) -> Float[np.ndarray, " plume"]: ...


def parts_of_the_basin(plumes: Placed, count: int) -> Labels:
    """The part of each plume, from west to east, each part with about as many plumes.

    A source is whole in the part of its first plume.

    Examples:
        >>> of = np.array([-103.0, -101.0, -104.0, -102.0])
        >>> parts_of_the_basin(PlumeTable(of, of, of, of, of, of), 2).tolist()
        [0, 1, 0, 1]
    """
    _, first, source = np.unique(plumes.sources, return_index=True, return_inverse=True)
    where = plumes.longitudes[first][source]
    edges = np.quantile(where, np.arange(1, count) / count)
    return np.searchsorted(edges, where, side="right")


# --- which plumes come from the same source ---


def in_crowded_places(points: Positions, scenario: Entry) -> Marks:
    """Which plumes have others near them, though further than a well pad is wide."""
    near, far = scenario["crowded"]["between_m"]
    tree = spatial.cKDTree(points)
    within = [tree.query_ball_point(points, r, return_length=True) for r in (near, far)]
    return within[1] - within[0] >= scenario["crowded"]["plumes"]


def _by_radius(radius: float, fewest: int) -> Group:
    def group(points: Positions) -> Labels:
        found = clustering.density_clustering(points, radius, fewest)
        return clustering.alone_as_its_own(found)

    return group


def _by_cell(side: float, start: float) -> Group:
    return lambda points: clustering.square_cells(points, side, start * side)


def _agreement(
    plumes: PlumeTable,
    scenario: Entry,
    judged: str | None,
    groups: Sequence[Group],
    whole: bool = False,
) -> Float[np.ndarray, " score"]:
    # the adjusted Rand index on the plumes judged, once every plume has been grouped,
    # and the share of their sources found whole, as means over the ways to group them
    points = plumes.positions(scenario["centre_latitude"])
    kept = np.full(len(points), True)
    if judged is not None:
        kept = in_crowded_places(points, scenario) == (judged == "crowded")
    scores = []
    for group in groups:
        labels, truth = group(points), plumes.sources
        scores.append([clustering.adjusted_rand_index(labels[kept], truth[kept])])
        if whole:
            scores[-1].append(clustering.share_recovered(labels, truth, kept))
    return np.mean(scores, axis=0)


def _best(sizes: list[float], agreement: Callable[[float], np.ndarray]) -> float:
    return sizes[int(np.argmax([agreement(size) for size in sizes]))]


def names_by_distance(points: Positions, sources: np.ndarray) -> tuple[float, int]:
    """How far the names of the sources can be told from distance alone.

    Returns:
        The longest step it takes to link the plumes of any one source   [m], and how
        many pairs of plumes no further apart than that have different sources.

    Examples:
        >>> x = np.array([[0.0], [2.0], [3.0], [9.0]])
        >>> names_by_distance(x, np.array(["a", "a", "b", "b"]))
        (6.0, 2)
    """
    own = [points[sources == name] for name in np.unique(sources)]
    # the last two groups that single linkage joins are the longest step apart
    steps = [cluster.hierarchy.linkage(x)[-1, 2] for x in own if len(x) > 1]
    longest = float(max(steps, default=0.0))
    pairs = spatial.cKDTree(points).query_pairs(longest, output_type="ndarray")
    return longest, int(np.sum(sources[pairs[:, 0]] != sources[pairs[:, 1]]))


def _grouping_splits(
    scenario: Entry, variant: Entry, plumes: PlumeTable, later: PlumeTable
) -> Iterator[tuple[PlumeTable, PlumeTable]]:
    # the plumes the sizes are chosen on, and the ones to group
    if variant.get("held_out") == "later_years":
        # the authors named the sources of each year afresh
        years = later.days.astype("datetime64[Y]")
        for year in np.unique(years):
            yield plumes, later.where(years == year)
        return
    part = parts_of_the_basin(plumes, scenario["parts"])
    for held in range(scenario["parts"]):
        yield plumes.where(part != held), plumes.where(part == held)


def run_grouping(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    plumes: PlumeTable,
    later: PlumeTable,
) -> list[Outcome]:
    """Group the plumes of each held-out part by position, and compare the groups with
    the authors' sources.

    The rival puts together the plumes of one square cell. The radius and the side of a
    cell are the ones that agree best with the authors on the other parts.
    """
    require_plan(knowledge_base, scenario, ("density_clustering",))
    starts = np.arange(scenario["grid_starts"]) / scenario["grid_starts"]
    outcomes = []
    for variant in scenario["variants"]:
        fewest = variant.get("min_neighbours", scenario["min_neighbours"])
        judged = variant.get("judged")

        def best_radius(
            known: PlumeTable, judged: str | None, m: int = fewest
        ) -> float:
            return _best(
                scenario["radii_m"],
                lambda r: _agreement(known, scenario, judged, [_by_radius(r, m)]),
            )

        def best_side(known: PlumeTable) -> float:
            return _best(
                scenario["cells_m"],
                lambda a: _agreement(
                    known, scenario, None, [_by_cell(a, s) for s in starts]
                ),
            )

        found, rivals, radii, sides, names = [], [], [], [], []
        for known, asked in _grouping_splits(scenario, variant, plumes, later):
            radius = variant.get("radius_m") or best_radius(
                known, variant.get("radius_from")
            )
            side = best_side(known)
            cells = [_by_cell(side, s) for s in starts]
            found.append(
                _agreement(asked, scenario, judged, [_by_radius(radius, fewest)], True)
            )
            if variant.get("rival") == "the_one_radius":
                cells = [_by_radius(best_radius(known, None), fewest)]
            rivals.append(_agreement(asked, scenario, judged, cells, True))
            radii.append(radius)
            sides.append(side)
            points = asked.positions(scenario["centre_latitude"])
            names.append(names_by_distance(points, asked.sources))
        agreements, whole = np.transpose(found)
        rival_agreements, rival_whole = np.transpose(rivals)
        steps, close = np.transpose(names)
        extra = {
            "agreement": float(np.mean(agreements)),
            "rival_agreement": float(np.mean(rival_agreements)),
            "least_agreement": float(np.min(agreements)),
            "sources_whole": float(np.mean(whole)),
            "rival_sources_whole": float(np.mean(rival_whole)),
            "radius_min": float(min(radii)),
            "radius_max": float(max(radii)),
            "cell_min": float(min(sides)),
            "cell_max": float(max(sides)),
            "longest_step_m": float(np.max(steps)),
            "close_pairs_named_apart": float(np.sum(close)),
        }
        expected = scenario["expected"]
        # never quite nothing, so that two perfect groupings are a tie
        least = expected["least_score"]
        outcomes.append(
            score_splits(
                variant,
                [np.array([max(1.0 - value, least)]) for value in agreements],
                [np.array([max(1.0 - value, least)]) for value in rival_agreements],
                passed=extra["agreement"] >= expected["agreement_at_least"],
                skill_above=expected["skill_above"],
                margin_spreads=expected["margin_spreads"],
                extra=extra,
            )
        )
    return outcomes


# --- how big the large leaks are ---


RIVALS = {
    "lognormal": extremes.fit_lognormal,
    "exponential": extremes.fit_exponential,
}


def _sizes(plumes: PlumeTable, variant: Entry, threshold: float) -> np.ndarray:
    # one size a source, those above the threshold
    sizes = plumes.first_seen().rates
    if variant.get("size") == "mean":
        _, source = np.unique(plumes.sources, return_inverse=True)
        sizes = np.bincount(source, plumes.rates) / np.bincount(source)
    return sizes[sizes > threshold]


def _size_splits(
    scenario: Entry,
    variant: Entry,
    plumes: PlumeTable,
    later: PlumeTable,
    threshold: float,
) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    # each sample to fit, with the samples that fit is judged on
    if "aircraft" in variant:
        plumes = plumes.where(plumes.aircraft == variant["aircraft"])
    if variant.get("held_out") == "parts_of_the_basin":
        part = parts_of_the_basin(plumes, variant["parts"])
        tables = [
            (plumes.where(part != k), [plumes.where(part == k)])
            for k in range(variant["parts"])
        ]
    else:
        month = later.days.astype("datetime64[M]").astype(str)
        campaigns = scenario["later_campaigns"]
        tables = [(plumes, [later.where(month == of) for of in campaigns])]
    return [
        (
            _sizes(known, variant, threshold),
            [_sizes(table, variant, threshold) for table in asked],
        )
        for known, asked in tables
    ]


def run_sizes(
    knowledge_base: KnowledgeBase,
    scenario: Entry,
    plumes: PlumeTable,
    later: PlumeTable,
) -> list[Outcome]:
    """Fit the sizes of the large leaks of one season, and judge the fit on others.

    A score is exp(−mean log p) of the leaks held out, in kg/h, so a skill is by how
    much more likely the plan makes each of them than the rival does. A variant with
    ``leaks`` fits that many, drawn again and again, and keeps the middle score of each
    fit. The middle hides the draws whose score is infinite, since the Pareto they give
    ends below a leak held out: ``rules_a_leak_out`` is the share of those.
    """
    require_plan(knowledge_base, scenario, ("maximum_likelihood",))
    outcomes = []
    for variant in scenario["variants"]:
        threshold = float(
            variant.get("threshold_kg_per_h", scenario["threshold_kg_per_h"])
        )
        rng = np.random.default_rng(scenario["seed"])
        fits = (extremes.fit_pareto, RIVALS[variant.get("rival", "lognormal")])
        samples = _size_splits(scenario, variant, plumes, later, threshold)
        very_large = scenario["very_large_kg_per_h"]
        few = variant.get("leaks")
        scores, shares, shapes, unbounded = [], [], [], []
        # one round a draw of a few leaks, or a single one with them all
        for _ in range(scenario["draws"] if few else 1):
            losses, above = [], []
            for known, asked in samples:
                sample = rng.choice(known, few, replace=False) if few else known
                found = [fit(sample, threshold) for fit in fits]
                # −log p of each leak, by the plan and by the rival
                losses += [
                    [-fit.log_density(sizes) for fit in found] for sizes in asked
                ]
                above.append([fit.share_above(very_large) for fit in found])
                unbounded.append([fit.no_maximum for fit in found])
                shapes.append(found[0].shape)
            per_split = [[np.mean(loss) for loss in split] for split in losses]
            whole = [np.mean(np.concatenate(of)) for of in zip(*losses, strict=True)]
            scores.append(np.exp([*per_split, whole]))
            shares.append(np.mean(above, axis=0))
        # the middle of the rounds, by split and by fit; the last row is all the leaks
        middle = np.median(scores, axis=0)
        plan, rival = middle[-1]
        held = np.concatenate([sizes for _, asked in samples for sizes in asked])
        shares_above = np.median(shares, axis=0)
        no_maximum = np.mean(unbounded, axis=0)
        fitted = float(np.mean([known.size for known, _ in samples]))
        expected = scenario["expected"]
        split_skills = tuple(float(1.0 - mine / its) for mine, its in middle[:-1])
        outcomes.append(
            Outcome(
                variant["id"],
                variant["expect"],
                float(plan),
                float(rival),
                split_skills,
                wins(
                    float(1.0 - plan / rival),
                    split_skills,
                    expected["skill_above"],
                    expected["margin_spreads"],
                ),
                {
                    "leaks_fitted": float(few or fitted),
                    "leaks_held_out": float(held.size),
                    "shape": float(np.median(shapes)),
                    "share_very_large": float(shares_above[0]),
                    "rival_share_very_large": float(shares_above[1]),
                    "found_very_large": float(np.mean(held > very_large)),
                    "no_maximum": float(no_maximum[0]),
                    "rival_no_maximum": float(no_maximum[1]),
                    # the plan's score on all the leaks held out
                    "rules_a_leak_out": float(np.mean(np.isinf(scores), axis=0)[-1, 0]),
                },
            )
        )
    return outcomes
