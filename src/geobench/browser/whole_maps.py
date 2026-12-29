"""What the root mean square error of a bench with holes in maps cannot see: how far
the front moved, how sharp the maps are, and which wavelengths they hold. It needs whole
maps, so a day counts only when every method filled it."""

from __future__ import annotations

from typing import Any

import numpy as np
from jaxtyping import Bool, Float

from geobench.browser.fills import Entry, Read, maps_of
from geobench.core.fields import FilledMaps
from geobench.kb.backends.numpy.fields import steepness
from geobench.scores.fronts import (
    cell_size,
    front_shifts,
    mean_spectrum,
    sharpness_ratio,
)


Maps = Float[np.ndarray, "time y x"]


def _answers(bench: Entry, read: Read) -> dict[str, tuple[FilledMaps, Maps]]:
    # the saved file of each result, and which of its maps are the answer
    found = {r["id"]: maps_of(r, {}, read) for r in bench["results"]}
    return {
        name: (one[0], getattr(one[0], one[1]))
        for name, one in found.items()
        if one is not None
    }


def whole_days(
    answers: dict[str, tuple[FilledMaps, Maps]],
) -> Bool[np.ndarray, " time"]:
    """The days on which no answer leaves a cell empty."""
    whole = [np.isfinite(estimate).all(axis=(1, 2)) for _, estimate in answers.values()]
    return np.all(whole, axis=0)


def score_whole_maps(bench: Entry, read: Read) -> dict[str, float]:
    """The scores of the front, over the days that every method filled.

    Args:
        bench: The bench's record. ``steep_quantile`` is the quantile of the slopes
            whose ratio is the sharpness.
        read: Gives the maps a variant of the scenario saved.

    Returns:
        ``<result>.front_moved``, the mean over the days of the shift, in whole cells,
        that best lines up the slopes of the answer with the true ones [km];
        ``<result>.front_moved_days``, the share of days on which it is not zero [%];
        and ``<result>.sharpness``, the slope of the steep cells over the true one. Each
        is over all those days, and with ``_split_<k>`` for each split that has one.
        ``whole.days`` is how many days those are, and ``whole.of`` out of how many.
    """
    answers = _answers(bench, read)
    whole = whole_days(answers)
    metrics = {"whole.days": float(whole.sum()), "whole.of": float(whole.size)}
    for name, (fields, estimate) in answers.items():
        axes = fields.latitudes, fields.longitudes
        slopes = steepness(estimate[whole], *axes)
        true_slopes = steepness(fields.reference[whole], *axes)
        moved = front_shifts(slopes, true_slopes, cell_size(*axes))
        splits = fields.splits[whole]
        groups = {"": np.ones(splits.size, bool)}
        groups |= {f"_split_{split}": splits == split for split in np.unique(splits)}
        for suffix, days in groups.items():
            metrics[f"{name}.front_moved{suffix}"] = float(moved[days].mean())
            moves = 100 * float((moved[days] > 0).mean())
            metrics[f"{name}.front_moved_days{suffix}"] = moves
            metrics[f"{name}.sharpness{suffix}"] = sharpness_ratio(
                slopes[days], true_slopes[days], bench["steep_quantile"]
            )
    return metrics


def spectrum_file(bench: Entry, read: Read) -> dict[str, Any]:
    """The power of the maps by wavenumber, for the page's plot.

    Args:
        bench: The bench's record.
        read: Gives the maps a variant of the scenario saved.

    Returns:
        ``wavenumber`` [cycle/km], without the mean and up to the finest wave that the
        grid holds in both directions; and ``power`` [unit² per cycle/km], the mean over
        the days that every method filled, of the ``truth`` and of each result.
    """
    answers = _answers(bench, read)
    whole = whole_days(answers)
    fields, _ = next(iter(answers.values()))
    spacing = cell_size(fields.latitudes, fields.longitudes)
    maps = {"truth": fields.reference} | {n: maps for n, (_, maps) in answers.items()}
    found = {n: mean_spectrum(m[whole], spacing) for n, m in maps.items()}
    wavenumber, _ = found["truth"]
    kept = (wavenumber > 0) & (wavenumber <= 0.5 / max(spacing))
    return {
        "wavenumber": wavenumber[kept].round(7).tolist(),
        "power": {
            name: [float(f"{v:.4g}") for v in power[kept]]
            for name, (_, power) in found.items()
        },
    }
