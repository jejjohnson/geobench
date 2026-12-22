"""The scenarios on the plumes seen from aircraft: which of them come from the same
source, and how big the large leaks are."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase
from jaxtyping import Bool, Float, Int
from scipy import spatial, stats

from geobench.kb.backends.numpy import clustering, extremes
from geobench.kb.runners.held_out_years import Outcome, require_plan, score_splits
from geobench.worlds.observers.plumes import PlumeTable


Positions = Float[np.ndarray, "plume coord"]
Labels = Int[np.ndarray, " plume"]
Marks = Bool[np.ndarray, " plume"]


def parts_of_the_basin(plumes: PlumeTable, count: int) -> Labels:
    """The part of each plume, from west to east, each part with as many plumes.

    Examples:
        >>> of = np.array([-103.0, -101.0, -104.0, -102.0])
        >>> parts_of_the_basin(PlumeTable(of, of, of, of, of, of), 2).tolist()
        [0, 1, 0, 1]
    """
    edges = np.quantile(plumes.longitudes, np.arange(1, count) / count)
    return np.searchsorted(edges, plumes.longitudes, side="right")


# --- which plumes come from the same source ---


def in_crowded_places(points: Positions, scenario: Entry) -> Marks:
    """Which plumes have others near them, though further than a well pad is wide."""
    near, far = scenario["crowded"]["between_m"]
    tree = spatial.cKDTree(points)
    within = [tree.query_ball_point(points, r, return_length=True) for r in (near, far)]
    return within[1] - within[0] >= scenario["crowded"]["plumes"]


def _agreement(
    plumes: PlumeTable,
    scenario: Entry,
    judged: str | None,
    group: Callable,
    score: Callable = clustering.adjusted_rand_index,
) -> float:
    # the score on the plumes judged, once every plume has been grouped
    points = plumes.positions(scenario["centre_latitude"])
    crowded = in_crowded_places(points, scenario)
    kept = {None: crowded | True, "crowded": crowded, "sparse": ~crowded}[judged]
    return score(group(points)[kept], plumes.sources[kept])


def _disagreement(agreement: float) -> Float[np.ndarray, " 1"]:
    # never quite nothing, so that two perfect groupings are a tie
    return np.array([max(1.0 - agreement, 1e-9)])


def _best(sizes: list[float], agreement: Callable[[float], float]) -> float:
    return sizes[int(np.argmax([agreement(size) for size in sizes]))]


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

        def by_radius(
            table: PlumeTable,
            where: str | None,
            radius: float,
            fewest: int = fewest,
            score: Callable = clustering.adjusted_rand_index,
        ) -> float:
            def group(points: Positions) -> Labels:
                found = clustering.density_clustering(points, radius, fewest)
                return clustering.alone_as_its_own(found)

            return _agreement(table, scenario, where, group, score)

        def by_cell(
            table: PlumeTable,
            where: str | None,
            side: float,
            score: Callable = clustering.adjusted_rand_index,
        ) -> float:
            # the mean over where the grid starts, the same along both axes
            found = [
                _agreement(
                    table,
                    scenario,
                    where,
                    lambda points, s=start: clustering.square_cells(
                        points, side, s * side
                    ),
                    score,
                )
                for start in starts
            ]
            return float(np.mean(found))

        agreements, rivals, radii, sides, whole = [], [], [], [], []
        for known, asked in _grouping_splits(scenario, variant, plumes, later):
            where = variant.get("radius_from")
            one = _best(scenario["radii_m"], lambda r, k=known: by_radius(k, None, r))
            radius = variant.get("radius_m", one)
            if where is not None:
                radius = _best(
                    scenario["radii_m"],
                    lambda r, k=known, w=where: by_radius(k, w, r),
                )
            side = _best(scenario["cells_m"], lambda a, k=known: by_cell(k, None, a))
            agreements.append(by_radius(asked, judged, radius))
            rivals.append(
                by_radius(asked, judged, one)
                if variant.get("rival") == "the_one_radius"
                else by_cell(asked, judged, side)
            )
            whole.append(
                (
                    by_radius(asked, judged, radius, score=clustering.share_recovered),
                    by_cell(asked, judged, side, clustering.share_recovered),
                )
            )
            radii.append(radius)
            sides.append(side)
        extra = {
            "agreement": float(np.mean(agreements)),
            "rival_agreement": float(np.mean(rivals)),
            "least_agreement": float(min(agreements)),
            "sources_whole": float(np.mean(whole, axis=0)[0]),
            "cells_whole": float(np.mean(whole, axis=0)[1]),
            "radius_min": float(min(radii)),
            "radius_max": float(max(radii)),
            "cell_min": float(min(sides)),
            "cell_max": float(max(sides)),
        }
        expected = scenario["expected"]
        outcomes.append(
            score_splits(
                variant,
                [_disagreement(value) for value in agreements],
                [_disagreement(value) for value in rivals],
                passed=extra["agreement"] >= expected["agreement_at_least"],
                skill_above=expected["skill_above"],
                extra=extra,
            )
        )
    return outcomes


# --- how big the large leaks are ---


@dataclasses.dataclass(frozen=True)
class SizeFit:
    """A distribution fitted to the leaks above a threshold.

    Args:
        log_density: log p(x | x > u) of a size x above the threshold u.
        share_above: P(X > x | X > u).
        no_maximum: Whether the likelihood still grows at the edge of the family.
        shape: The shape ξ of a generalised Pareto distribution, NaN for another.
    """

    log_density: Callable[[np.ndarray], np.ndarray]
    share_above: Callable[[float], float]
    no_maximum: bool = False
    shape: float = np.nan


def fit_pareto(sizes: Float[np.ndarray, " leak"], threshold: float) -> SizeFit:
    """The generalised Pareto distribution of x − u, by maximum likelihood.

    A shape of −1 is the edge of what the cost allows: a search that ends there was
    still climbing, towards a density without bound at the largest leak.
    """
    excess = sizes - threshold
    unit = float(np.mean(excess))
    scale, shape = extremes.maximum_likelihood(
        extremes.excess_cost(excess / unit), np.array([1.0, 0.1])
    )
    found = stats.genpareto(shape, loc=threshold, scale=scale * unit)
    return SizeFit(
        found.logpdf, lambda x: float(found.sf(x)), bool(shape < -0.999), float(shape)
    )


def fit_exponential(sizes: Float[np.ndarray, " leak"], threshold: float) -> SizeFit:
    """The exponential distribution of x − u, whose best scale is the mean."""
    found = stats.expon(loc=threshold, scale=np.mean(sizes - threshold))
    return SizeFit(found.logpdf, lambda x: float(found.sf(x)))


def fit_lognormal(sizes: Float[np.ndarray, " leak"], threshold: float) -> SizeFit:
    """The lognormal cut off at u, by maximum likelihood.

    As its centre moves down and its spread grows, a cut lognormal becomes the power
    law α uᵅ x^(−α−1). Where that limit fits better than every lognormal, none is best.
    """
    logs = np.log(sizes)
    cost = extremes.cut_lognormal_cost(sizes, threshold)
    centre, spread = extremes.maximum_likelihood(
        cost, np.array([np.mean(logs), np.std(logs)])
    )
    start = np.log(threshold) if threshold > 0.0 else -np.inf
    # α̂ = 1 / mean log(x / u), so that −log likelihood = Σ_i (log x_i − log α̂ + 1)
    steepness = 1.0 / np.mean(logs - start)
    limit = np.sum(logs - np.log(steepness) + 1.0) if threshold > 0.0 else np.inf

    def share_above(size: float) -> float:
        above = stats.norm.logsf([np.log(size), start], centre, spread)
        return float(np.exp(above[0] - above[1]))

    return SizeFit(
        lambda x: extremes.cut_lognormal_log_density(x, threshold, centre, spread),
        share_above,
        # to the precision the search stops at
        bool(limit < cost(np.array([centre, spread])) + 1e-6),
    )


RIVALS = {"lognormal": fit_lognormal, "exponential": fit_exponential}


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
    ``leaks`` fits that many, drawn again and again, and keeps the middle score.
    """
    require_plan(knowledge_base, scenario, ("maximum_likelihood",))
    outcomes = []
    for variant in scenario["variants"]:
        threshold = float(
            variant.get("threshold_kg_per_h", scenario["threshold_kg_per_h"])
        )
        rng = np.random.default_rng(scenario["seed"])
        fits = (fit_pareto, RIVALS[variant.get("rival", "lognormal")])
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
        outcomes.append(
            Outcome(
                variant["id"],
                variant["expect"],
                float(plan),
                float(rival),
                tuple(float(1.0 - mine / its) for mine, its in middle[:-1]),
                bool(1.0 - plan / rival > scenario["expected"]["skill_above"]),
                {
                    "leaks_fitted": float(few or fitted),
                    "leaks_held_out": float(held.size),
                    "shape": float(np.median(shapes)),
                    "share_very_large": float(shares_above[0]),
                    "rival_share_very_large": float(shares_above[1]),
                    "found_very_large": float(np.mean(held > very_large)),
                    "no_maximum": float(no_maximum[0]),
                    "rival_no_maximum": float(no_maximum[1]),
                },
            )
        )
    return outcomes
