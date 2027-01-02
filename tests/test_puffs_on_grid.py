"""Puffs on a grid: the sum against the density itself."""

import numpy as np
from scipy.stats import multivariate_normal

from geobench.worlds.referees.puffs_on_grid import puffs_on_grid


ALONG, ACROSS = np.array([120.0, 300.0]), np.array([-20.0, 45.0])
WIDE, MASS = np.array([30.0, 55.0]), np.array([2.0, 5.0])


def test_small_cells_hold_the_density() -> None:
    columns, rows = np.arange(0.0, 601.0, 2.0), np.arange(-300.0, 301.0, 3.0)
    gas = puffs_on_grid(MASS, ALONG, ACROSS, WIDE, columns, rows)
    x, y = (columns[1:] + columns[:-1]) / 2, (rows[1:] + rows[:-1]) / 2
    at = np.stack(np.meshgrid(x, y), -1)
    density = sum(
        m * multivariate_normal([a, c], s**2).pdf(at)
        for m, a, c, s in zip(MASS, ALONG, ACROSS, WIDE, strict=True)
    )
    assert gas.shape == (200, 300)
    # a mean over a cell of 3 m is off the middle's value by less than h² / (24 σ²) · 4
    np.testing.assert_allclose(gas, density, atol=2e-3 * density.max())


def test_the_gas_is_kept_on_any_grid_and_one_mass_serves_all() -> None:
    columns, rows = np.arange(-400.0, 1000.0, 40.0), np.arange(-500.0, 501.0, 25.0)
    each = puffs_on_grid(MASS, ALONG, ACROSS, WIDE, columns, rows)
    np.testing.assert_allclose(each.sum() * 40 * 25, MASS.sum(), rtol=1e-9)
    same = puffs_on_grid(3.0, ALONG, ACROSS, WIDE, columns, rows)
    np.testing.assert_allclose(same.sum() * 40 * 25, 6.0, rtol=1e-9)
