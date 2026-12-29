"""What the page of a bench with holes in maps shows: a score for each part, for each
age of a hole and for each season, and the maps themselves."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from jaxtyping import Bool, Float, Int
from scipy import stats

from geobench.core.fields import FilledMaps
from geobench.figures.packed import pack_field
from geobench.figures.standard.style import VARIABLES, colour_map
from geobench.kb.backends.numpy.fields import (
    gap_lengths,
    slope_kept,
    steepest,
    steepness,
    surrounded,
)


# the first day of 1970, which the engine of the docs' plots counts days from
EPOCH = datetime.date(1970, 1, 1).toordinal()
Entry = Mapping[str, Any]
Masks = Bool[np.ndarray, "time y x"]
Read = Callable[[str], FilledMaps]


def hidden_for(fields: FilledMaps) -> Int[np.ndarray, "time y x"]:
    """How many days in a row each hidden cell stays hidden, part by part."""
    lengths = np.empty(fields.seen.shape, int)
    for split in np.unique(fields.splits):
        days = fields.splits == split
        seen = fields.seen[days]
        found = gap_lengths(seen.reshape(seen.shape[0], -1))
        lengths[days] = found.reshape(seen.shape)
    return lengths


def steep_cells(fields: FilledMaps, share: float) -> Masks:
    """The steepest share of the true maps' cells and days, chosen in each part."""
    slopes = steepness(fields.reference, fields.latitudes, fields.longitudes)
    front = np.empty(slopes.shape, bool)
    for split in np.unique(fields.splits):
        days = fields.splits == split
        of_part = slopes[days]
        found = steepest(of_part.reshape(of_part.shape[0], -1), share)
        front[days] = found.reshape(of_part.shape)
    return front


def lasting(
    lengths: Int[np.ndarray, "*axes"], days: tuple[int, int] | list[int]
) -> Bool[np.ndarray, "*axes"]:
    """Where a number of days lies between two others, both included.

    Examples:
        >>> lasting(np.array([1, 2, 3, 4]), [2, 3]).tolist()
        [False, True, True, False]
    """
    return (lengths >= days[0]) & (lengths <= days[1])


def part_cells(fields: FilledMaps, part: Entry, front_share: float) -> Masks:
    """The hidden cells that one part of a bench is scored on.

    Args:
        fields: The maps.
        part: The part's record: ``gap_days`` keeps the holes that last so many days,
            from the first number to the second, and ``only_front`` the steepest cells.
        front_share: The share of cells that ``only_front`` keeps.
    """
    cells = fields.judged
    if "gap_days" in part:
        cells = cells & lasting(hidden_for(fields), part["gap_days"])
    if part.get("only_front"):
        cells = cells & steep_cells(fields, front_share)
    return cells


def add_rmse(
    metrics: dict[str, float],
    name: str,
    errors: Float[np.ndarray, "*axes"],
    cells: Bool[np.ndarray, "*axes"],
) -> None:
    """Put √ mean e² over some cells into the metrics, unless there are none.

    Nothing to score is no score, since a metrics file holds no NaN.
    """
    if cells.any():
        metrics[name] = float(np.sqrt(np.mean(errors[cells] ** 2)))


def maps_of(result: Entry, part: Entry, read: Read) -> tuple[FilledMaps, str] | None:
    """The saved file with a result's maps, and which of its maps they are.

    ``None`` if the part was not run. An empty part is one against the reference.
    """
    variant = result["maps"].get(part.get("truth", "maps"))
    return None if variant is None else (read(variant), result["from"])


def score_bench(bench: Entry, scenario: Entry, read: Read) -> dict[str, float]:
    """Every score of a bench, as flat metrics.

    Args:
        bench: The bench's record, with its ``parts``, its ``results`` and the ``ages``
            of holes, in days, to score apart.
        scenario: The scenario that ran, for the share of cells that count as the front.
        read: Gives the maps a variant of the scenario saved.

    Returns:
        ``<result>.<part>.rmse``, with ``_split_<k>`` for each split; ``<part>.cells``;
        ``<result>.hidden_<a>_to_<b>_days.rmse``; and ``<result>.slope_kept``, the slope
        along the hidden front over the true one, whole and by split. A score with no
        cells is left out.
    """
    share = scenario["front_share"]
    metrics: dict[str, float] = {}
    for part in bench["parts"]:
        for result in bench["results"]:
            found = maps_of(result, part, read)
            if found is None:
                continue
            fields, which = found
            cells = part_cells(fields, part, share)
            errors = getattr(fields, which) - fields.reference
            metrics[f"{part['id']}.cells"] = float(cells.sum())
            name = f"{result['id']}.{part['id']}.rmse"
            add_rmse(metrics, name, errors, cells)
            for split in np.unique(fields.splits):
                days = fields.splits == split
                add_rmse(metrics, f"{name}_split_{split}", errors[days], cells[days])
    for result in bench["results"]:
        fields = read(result["maps"]["maps"])
        estimate = getattr(fields, result["from"])
        errors = estimate - fields.reference
        lengths = hidden_for(fields)
        for first, last in bench["ages"]:
            cells = fields.judged & lasting(lengths, (first, last))
            name = f"hidden_{first}_to_{last}_days"
            add_rmse(metrics, f"{result['id']}.{name}.rmse", errors, cells)
            metrics[f"{name}.cells"] = float(cells.sum())
        slopes = steepness(fields.reference, fields.latitudes, fields.longitudes)
        front = surrounded(~fields.seen) & steep_cells(fields, share)
        axes = fields.latitudes, fields.longitudes
        if not front.any():
            continue
        name = f"{result['id']}.slope_kept"
        metrics[name] = slope_kept(estimate, slopes, front, *axes)
        for split in np.unique(fields.splits):
            days = fields.splits == split
            if not front[days].any():
                continue
            metrics[f"{name}_split_{split}"] = slope_kept(
                estimate[days], slopes[days], front[days], *axes
            )
    return metrics


def half_width(share: float) -> float:
    """How many standard deviations a central interval holding ``share`` reaches."""
    return round(float(stats.norm.ppf(0.5 + share / 2)), 4)


def packed_scale(
    variable: str, unit: str, fields: list[Float[np.ndarray, "*axes"]]
) -> dict[str, Any]:
    """One colour scale for several fields, as ``colourScale`` of the apps takes it.

    Args:
        variable: The name in ``VARIABLES`` that gives the colours, the limits and the
            title.
        unit: The unit on the bar.
        fields: What the scale has to cover.
    """
    from matplotlib.colors import to_hex

    drawn = VARIABLES[variable]
    limits = drawn.limits(*fields)
    colours = colour_map(drawn.colours)(np.linspace(0, 1, 256))
    return {
        "low": round(limits["vmin"], 2),
        "high": round(limits["vmax"], 2),
        "colours": [to_hex(colour)[1:] for colour in colours],
        "title": drawn.label,
        "unit": unit,
        "extend": "max" if drawn.scale == "from zero" else "both",
    }


def _ends(axis: Float[np.ndarray, " cell"]) -> list[float]:
    return [round(float(axis[0]), 6), round(float(axis[-1]), 6)]


def bench_maps(bench: Entry, read: Read) -> dict[str, dict[str, Any]]:
    """The data files behind the maps of a bench's page, by name.

    ``maps`` holds the true maps of one season and the cells that were seen;
    ``fill-<result>`` holds what a method put in the hidden cells of that season, and
    nothing elsewhere; ``errors`` holds the error of each cell over all the days.

    Args:
        bench: The bench's record. ``shown`` says which split to show and the steps that
            values and errors are rounded to.
        read: Gives the maps a variant of the scenario saved.
    """
    shown = bench["shown"]
    fields = read(bench["results"][0]["maps"]["maps"])
    days = fields.splits == shown["split"]
    grid = {"lon": _ends(fields.longitudes), "lat": _ends(fields.latitudes)}
    step, error_step = shown["step"], shown["error_step"]
    unit = bench["score"]["unit"]
    seen = np.where(fields.seen[days], 1.0, np.nan)
    files: dict[str, dict[str, Any]] = {
        "maps": grid
        | {
            "days": (fields.days[days] - EPOCH).tolist(),
            "truth": pack_field(fields.reference[days], step, (1, 1, 1)),
            "seen": pack_field(seen, 1.0, (0, 1, 1)),
            "scale": packed_scale("temperature", unit, [fields.reference[days]]),
        }
    }
    errors_by_cell: dict[str, Float[np.ndarray, "y x"]] = {}
    for result in bench["results"]:
        fields = read(result["maps"]["maps"])
        estimate = getattr(fields, result["from"])
        hidden = np.where(fields.seen, np.nan, estimate)[days]
        files[f"fill-{result['id']}"] = {"fill": pack_field(hidden, step, (1, 0, 0))}
        squares = np.where(fields.judged, (estimate - fields.reference) ** 2, 0.0)
        times = fields.judged.sum(axis=0)
        by_cell = np.sqrt(squares.sum(axis=0) / np.where(times, times, np.nan))
        errors_by_cell[result["id"]] = by_cell
    files["errors"] = grid | {
        "scale": packed_scale("error", unit, list(errors_by_cell.values())),
        "rmse": {
            name: pack_field(values, error_step, (1, 1))
            for name, values in errors_by_cell.items()
        },
    }
    return files
