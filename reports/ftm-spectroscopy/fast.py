"""The sum of the lines on an even grid, about thirty times faster: the feet of a line are smooth, so they need few points.

Each line is split in two. A smooth curve that is the line's foot beyond `CORE`, and a flat cap inside, is summed on a coarse grid. What is left near the centre is summed on the fine one.
"""

import numba
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import wofz


CORE = 1.0  # cm-1 from the centre, some 15 widths at the ground
COARSE = 0.05  # cm-1
CHUNK = 20_000  # lines at a time


@numba.njit(cache=True)
def foot(x, sigma, gamma):
    """A Lorentz line with the first two corrections for the speed, beyond `CORE`; inside, the parabola in x**2 that continues it."""
    x2 = max(x * x, CORE * CORE)
    a, b, g2 = gamma / np.pi, sigma * sigma, gamma * gamma
    d = x2 + g2
    value = a / d + a * b * (3 * x2 - g2) / d**3 + 3 * a * b * b * 5 / x2**3
    if x * x >= CORE * CORE:
        return value
    u = x * x - CORE * CORE
    slope = -a / d**2 - 6 * a * b / d**3  # of the value, in x**2
    return value + slope * u + a / d**3 * u * u


@numba.njit(cache=True)
def feet(grid, step, centre, strength, sigma, gamma, wing):
    total = np.zeros(grid.size)
    for i in range(centre.size):
        first = max(int(np.ceil((centre[i] - wing - grid[0]) / step)), 0)
        last = min(int(np.floor((centre[i] + wing - grid[0]) / step)), grid.size - 1)
        for k in range(first, last + 1):
            total[k] += strength[i] * foot(grid[k] - centre[i], sigma[i], gamma[i])
    return total


@numba.njit(cache=True)
def put(total, rows, columns, values):
    for i in range(rows.size):
        k = columns[i]
        if 0 <= k < total.size:
            total[k] += values[i]


@numba.njit(cache=True)
def caps(offset, strength, sigma, gamma, lines, wing):
    out = np.empty(offset.size)
    for k in range(offset.size):
        i = lines[k]
        out[k] = strength[i] * foot(offset[k], sigma[i], gamma[i])
    return out


def sum_of_lines(low, step, count, centre, strength, sigma, gamma, wing=25.0):
    """The sum of the Voigt lines at `low + step * k`, each cut at `wing`."""
    grid = np.arange(low - 4 * COARSE, low + step * count + 5 * COARSE, COARSE)
    total = CubicSpline(grid, feet(grid, COARSE, centre, strength, sigma, gamma, wing))(
        low + step * np.arange(count)
    )
    reach = np.arange(-int(CORE / step), int(CORE / step) + 2)
    for start in range(0, centre.size, CHUNK):
        part = slice(start, start + CHUNK)
        c, s, d, g = (v[part] for v in (centre, strength, sigma, gamma))
        first = np.floor((c - low) / step).astype(int)
        columns = (first[:, None] + reach).ravel()
        lines = np.repeat(np.arange(c.size), reach.size)
        offset = low + step * columns - c[lines]
        near = (np.abs(offset) < CORE) & (columns >= 0) & (columns < count)
        columns, lines, offset = columns[near], lines[near], offset[near]
        scale = d[lines] * np.sqrt(2)
        shape = wofz((offset + 1j * g[lines]) / scale).real / (scale * np.sqrt(np.pi))
        put(
            total, lines, columns, s[lines] * shape - caps(offset, s, d, g, lines, wing)
        )
    return total
