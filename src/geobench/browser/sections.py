"""What the page of a bench shows when a filter maps sections from a few visits a cycle:
a score by how lively a box is and by how far it lies from a visit, and the maps."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from jaxtyping import Bool, Float, Int
from scipy import ndimage

from geobench.browser.fills import EPOCH, Entry, add_rmse, half_width, packed_scale
from geobench.core.fields import MappedSections
from geobench.figures.packed import pack_field
from geobench.scores.calibration import share_inside
from geobench.scores.fronts import KM_PER_DEGREE


Maps = Float[np.ndarray, "try section time box"]
Boxes = Bool[np.ndarray, "try section time box"]
ReadSections = Callable[[str], MappedSections]


def _answer(result: Entry, read: ReadSections) -> tuple[Maps, Maps, Boxes]:
    # the maps, the spread and the visits of a result: the variant's method or its rival
    mapped = read(result["maps"]["maps"])
    if result["from"] == "rival":
        return mapped.rival, mapped.rival_spread, mapped.rival_visited
    return mapped.prediction, mapped.spread, mapped.visited


def boxes_away(visited: Boxes) -> Int[np.ndarray, "try section time box"]:
    """How many boxes each lies from the nearest one visited in the same cycle.

    Examples:
        >>> boxes_away(np.array([[[[True, False, False, False, True]]]])).tolist()
        [[[[0, 1, 2, 1, 0]]]]
    """
    # a step to another cycle, section or try costs more than a whole section
    far = (visited.shape[-1],) * (visited.ndim - 1)
    away = ndimage.distance_transform_edt(~visited, sampling=(*far, 1))
    return np.rint(away).astype(int)


def lively_half(
    reference: Float[np.ndarray, "section time box"],
) -> Bool[np.ndarray, "section box"]:
    """The half of the boxes of each section whose true height varied the most.

    Examples:
        >>> heights = np.array([[[0.0, 0.0], [1.0, 9.0]]])
        >>> lively_half(heights).tolist()
        [[False, True]]
    """
    order = np.argsort(np.argsort(reference.std(axis=1), axis=1), axis=1)
    return order >= reference.shape[2] / 2


def _part_boxes(part: Entry, mapped: MappedSections) -> Boxes:
    lively = lively_half(mapped.reference)
    chosen = {"all": lively | True, "lively": lively, "quiet": ~lively}[part["boxes"]]
    return np.broadcast_to(chosen[None, :, None, :], mapped.prediction.shape)


def score_sections(bench: Entry, read: ReadSections) -> dict[str, float]:
    """Every score of a bench on mapped sections, as flat metrics.

    Args:
        bench: The bench's record, with its ``results``, its ``parts``, whose ``boxes``
            are ``all`` or the ``lively`` or ``quiet`` half of each section, the
            ``distances`` to a visit to score apart   [box], and the share of its
            ``interval``.
        read: Gives the sections a variant of the scenario saved.

    Returns:
        ``<part>.cells``, the true heights scored in one try;
        ``<result>.<part>.rmse``, with ``_split_<k>`` for each split;
        ``<result>.<part>.visits``, how many of 100 visits went there;
        ``<result>.away_<a>_to_<b>.rmse``, over the boxes that lay so far from a visit,
        and ``.share``, how many of 100 those are;
        ``<result>.stated``, the error that the method states, and ``.inside``, how many
        of 100 true heights its interval holds. ``cycles``, ``sections``, ``boxes``,
        ``tries`` and ``visits`` count what was mapped.
    """
    first = read(bench["results"][0]["maps"]["maps"])
    tries, sections, cycles, boxes = first.prediction.shape
    metrics = {
        "tries": float(tries),
        "sections": float(sections),
        "cycles": float(cycles),
        "boxes": float(boxes),
        "visits": float(first.visited.sum() / (tries * sections * cycles)),
    }
    parts = {part["id"]: _part_boxes(part, first) for part in bench["parts"]}
    for part, cells in parts.items():
        metrics[f"{part}.cells"] = float(cells[0].sum())
    for result in bench["results"]:
        estimate, spread, visited = _answer(result, read)
        errors, name = estimate - first.reference, result["id"]
        for part, cells in parts.items():
            add_rmse(metrics, f"{name}.{part}.rmse", errors, cells)
            for split in np.unique(first.splits):
                held = cells & (first.splits == split)[:, None]
                add_rmse(metrics, f"{name}.{part}.rmse_split_{split}", errors, held)
            share = np.sum(visited & cells) / np.sum(visited)
            metrics[f"{name}.{part}.visits"] = 100 * float(share)
        away = boxes_away(visited)
        for near, far in bench["distances"]:
            cells = (away >= near) & (away <= far)
            add_rmse(metrics, f"{name}.away_{near}_to_{far}.rmse", errors, cells)
            metrics[f"{name}.away_{near}_to_{far}.share"] = 100 * float(cells.mean())
        metrics[f"{name}.stated"] = float(np.sqrt(np.mean(spread**2)))
        inside = np.abs(errors) <= half_width(bench["interval"]) * spread
        metrics[f"{name}.inside"] = 100 * float(inside.mean())
    return metrics


def _spectrum(maps: Float[np.ndarray, "*axes box"], spacing: float) -> tuple:
    from diagnostix import spectra

    found = spectra.power_spectrum(maps, spacing)
    power = np.asarray(found.power).reshape(-1, found.wavenumber.size).mean(axis=0)
    # not the mean, nor the longest wave, which the straight line taken away eats into
    return np.asarray(found.wavenumber)[2:], power[2:]


def section_files(bench: Entry, read: ReadSections) -> dict[str, dict[str, Any]]:
    """The data files behind the plots of a bench's page, by name.

    ``sections`` holds the true heights, the days and the places; ``answer-<result>``
    the maps of a method, the spread it states and the boxes it visited; ``errors`` its
    error in each box; ``calibration`` the share of the true heights inside the interval
    of each stated share; and ``spectrum`` the power along a section by wavenumber.

    Args:
        bench: The bench's record. ``shown`` says the step that values are rounded to.
        read: Gives the sections a variant of the scenario saved.
    """
    step, unit = bench["shown"]["step"], bench["score"]["unit"]
    first = read(bench["results"][0]["maps"]["maps"])
    truth = first.reference
    answers = {result["id"]: _answer(result, read) for result in bench["results"]}
    errors = {
        name: np.sqrt(np.mean((estimate - truth) ** 2, axis=(0, 2))).T
        for name, (estimate, _, _) in answers.items()
    }
    spreads = [spread for _, spread, _ in answers.values()]
    stated = np.arange(1, 100) / 100
    spacing = float(np.mean(np.diff(first.latitudes))) * KM_PER_DEGREE
    wavenumber, power = _spectrum(truth, spacing)
    powers = {"truth": power}
    files: dict[str, dict[str, Any]] = {
        "sections": {
            "days": (first.days - EPOCH).tolist(),
            "splits": first.splits.tolist(),
            "lon": first.longitudes.tolist(),
            "lat": first.latitudes[[0, -1]].tolist(),
            "km_per_box": round(spacing, 1),
            "truth": pack_field(truth, step, (0, 1, 1)),
            "scale": packed_scale("height_anomaly", unit, [truth]),
            "spread_scale": packed_scale("spread", unit, spreads),
        },
        "calibration": {"stated": stated.tolist(), "inside": {}},
    }
    for name, (estimate, spread, visited) in answers.items():
        files[f"answer-{name}"] = {
            "value": pack_field(estimate, step, (0, 0, 1, 1)),
            "spread": pack_field(spread, step, (0, 0, 1, 1)),
            "visited": pack_field(
                np.where(visited, 1.0, np.nan), 1.0, (0,) * visited.ndim
            ),
        }
        inside = share_inside(((estimate - truth) / spread).ravel(), stated)
        files["calibration"]["inside"][name] = inside.round(4).tolist()
        powers[name] = _spectrum(estimate, spacing)[1]
    files["errors"] = {
        "lon": first.longitudes[[0, -1]].tolist(),
        "lat": first.latitudes[[0, -1]].tolist(),
        "kernel": "nearest",
        "scale": packed_scale("error", unit, list(errors.values())),
        "rmse": {name: pack_field(one, 0.01, (0, 0)) for name, one in errors.items()},
    }
    files["spectrum"] = {
        "wavenumber": wavenumber.round(7).tolist(),
        "power": {
            name: [float(f"{v:.4g}") for v in one] for name, one in powers.items()
        },
    }
    return files
