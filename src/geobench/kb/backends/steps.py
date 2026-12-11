"""The steps of the methane flux parse, as a backend supplies them."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np


Quantify = Callable[[np.ndarray, np.ndarray, float, float, float], tuple[float, float]]


@dataclasses.dataclass(frozen=True)
class Steps:
    """The steps of the parse, as one backend runs them.

    Args:
        name: Name of the backend.
        retrieve: Spectra, target and observed cells to the column in the units of
            1 / target, and its standard deviation.
        convert: Column in ppm m and the clause's factor to column mass   [kg m⁻²].
        mask: Column mass and observed cells to the plume's cells.
        quantify: By strategy name: column mass, mask, wind speed, cell size and
            the noise of one cell to the flux and its relative noise.
    """

    name: str
    retrieve: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, float]]
    convert: Callable[[np.ndarray, float], np.ndarray]
    mask: Callable[[np.ndarray, np.ndarray], np.ndarray]
    quantify: dict[str, Quantify]
