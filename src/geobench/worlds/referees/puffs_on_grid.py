"""Puffs at places that the caller knows, as column mass on a grid.

`puff_plume.puff_plume_column` draws its own wind and does the same sum inside. It keeps
its copy for now: the networks of four reports were trained on it, and a change to its
file would make all of those stages run again.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float
from scipy.special import ndtr


def puffs_on_grid(
    mass: float | Float[np.ndarray, " puff"],
    along: Float[np.ndarray, " puff"],
    across: Float[np.ndarray, " puff"],
    wide: Float[np.ndarray, " puff"],
    columns: Float[np.ndarray, " column+1"],
    rows: Float[np.ndarray, " row+1"],
) -> Float[np.ndarray, "row column"]:
    """Column mass of round puffs, averaged over each cell.

    Ω = Σ_k m_k N(·; c_k, σ_k² I), averaged over each cell: m_k (Φ share of the row)
    (Φ share of the column) / (cell area)

    Args:
        mass: m_k, one number for all puffs or one for each   [kg].
        along, across: the middle c_k of each puff, along columns and rows   [m].
        wide: σ_k   [m].
        columns, rows: the edges of the cells, evenly spaced and rising   [m].

    Returns:
        Ω   [kg m⁻²].

    Examples:
        >>> edges = np.linspace(-50.0, 50.0, 11)
        >>> here = np.zeros(1)
        >>> gas = puffs_on_grid(2.0, here, here, here + 5.0, edges, edges)
        >>> round(float(gas.sum() * 10.0**2), 6)
        2.0
    """

    def inside(at, edges):
        return np.diff(ndtr((edges - at[:, None]) / wide[:, None]), axis=1)

    area = (columns[1] - columns[0]) * (rows[1] - rows[0])
    # Ω = Σ_k m_k (share in the row) (share in the column) / area
    shares = (np.broadcast_to(mass, along.shape) * inside(across, rows).T) / area
    return shares @ inside(along, columns)
