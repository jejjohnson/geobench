"""The priors that the extremes tutorials give to the three numbers of a GEV."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from jaxtyping import Float

    Cells = Float[np.ndarray, " cell"]


def gev_log_prior(prior: Mapping[str, float]) -> Callable[..., Cells]:
    """log p(μ, σ, ξ) up to a constant, for `GridPosterior`: μ ~ N(centre, reach²),
    σ ~ HN(spread), ξ ~ N(0, shape²).

    Args:
        prior: The settings `centre`, `reach`, `spread` and `shape` of a report.

    Examples:
        >>> asked = {"centre": 40.0, "reach": 5.0, "spread": 5.0, "shape": 0.2}
        >>> float(gev_log_prior(asked)(location=45.0, scale=5.0, shape=0.2))
        -1.5
    """

    def log_prior(location: Cells, scale: Cells, shape: Cells) -> Cells:
        return -0.5 * (
            ((location - prior["centre"]) / prior["reach"]) ** 2
            + (scale / prior["spread"]) ** 2
            + (shape / prior["shape"]) ** 2
        )

    return log_prior
