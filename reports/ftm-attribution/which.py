"""Ways to name the site behind a plume, by their simplest rules and by chances."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from air import HERE, HOUR
from field import CELL, CELLS, CENTRES, NOISE, noticed, points, wrapped
from plumax.lagrangian import linear_gaussian_inversion
from scipy.ndimage import gaussian_filter, label
from who import LEARNED, chances

from geobench.tutorials.groups import TOUCH
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def bands(off):
    """Which pictures have a good, a usual and a bad wind, by its error [degrees]."""
    near, far = CONFIG["bands"]
    return [off < near, (off >= near) & (off < far), off >= far]


def read_cases(name):
    """The pictures of one set of `make_cases.py`, as a list."""
    with np.load(HERE / "fits/cases.npz") as f:
        keys = [k for k in f.files if k.startswith(f"{name}_") and k != f"{name}_tried"]
        made = {k.removeprefix(f"{name}_"): f[k] for k in keys}
    count = len(made["place"])
    return [{k: v[i] for k, v in made.items()} for i in range(count)]


def nearest(sites, place):
    return int(np.hypot(*(sites - place).T).argmin())


def strongest(case):
    """The middle of the strongest cell of the blurred picture."""
    soft = gaussian_filter(case["seen"], CONFIG["blur"])
    row, column = np.unravel_index(soft.argmax(), soft.shape)
    return np.array([CENTRES[column], CENTRES[row]])


def head(case):
    """The cell of the largest group that lies furthest upwind, if the wind is as
    told."""
    names, _ = label(noticed(case["seen"]), TOUCH)
    large = np.bincount(names.ravel())[1:].argmax() + 1
    row, column = np.nonzero(names == large)
    at = np.stack([CENTRES[column], CENTRES[row]], -1)
    way = np.array([np.cos(case["told_turn"]), np.sin(case["told_turn"])])
    return at[(at @ way).argmin()]


def upwind(sites, case):
    """The nearest site in a cone upwind of the strongest cell."""
    off = sites - strongest(case)
    turn = np.arctan2(-off[:, 1], -off[:, 0]) - case["told_turn"]
    turn = np.degrees(np.abs(wrapped(turn)))
    far = np.hypot(*off.T) + 1e9 * (turn > CONFIG["cone"])
    return int(far.argmin())


def footprint_matrix(sites, turn, wind, footprints, parts=3):
    """H: what 1 kg/h at each site puts into each cell of the square   [kg m-2]
    (cell, site)."""
    fine = (CENTRES[:, None] + points(CELL, parts)).ravel()
    e, n = np.meshgrid(fine, fine)
    columns = []
    for east, north in sites:
        x, y = e - east, n - north
        upwind = x * np.cos(turn) + y * np.sin(turn)
        aside = -x * np.sin(turn) + y * np.cos(turn)
        gas = np.zeros(x.shape, "float32")
        near = (upwind > -CELL) & (np.abs(aside) < 0.6 * upwind + CELL)
        gas[near] = footprints(upwind[near], aside[near], wind)
        columns.append(gas.reshape(CELLS, parts, CELLS, parts).mean((1, 3)).ravel())
    return np.stack(columns, -1) / HOUR


@jax.jit
def _solve(matrix, y):
    prior, count = CONFIG["prior"], matrix.shape[1]
    # Qᵀ y, one number a site, holds all that the picture says about the rates
    turned, matrix = jnp.linalg.qr(matrix)
    y = turned.T @ y
    solved = linear_gaussian_inversion(
        matrix,
        y,
        prior_mean=jnp.full(count, prior["rate"]),
        prior_cov=jnp.eye(count) * prior["spread"] ** 2,
        obs_variance=jnp.ones(len(matrix)),
    )
    return solved.mean, solved.std


def inverted(matrix, seen):
    """The rates of all sites at once and their standard deviations [kg/h], with
    plumax."""
    # in units of the noise, so that the numbers are near one
    return map(np.asarray, _solve(matrix / NOISE, seen.ravel() / NOISE))


def ranked(case, field, weight=None, nobody=CONFIG["nobody"], places="places"):
    """P(j | y): first nobody, then every site."""
    weight = np.ones(len(field.sites)) if weight is None else weight
    slack = json.loads(LEARNED.read_text())["slack"]
    return chances(case[places].astype(float), field.sites, weight, nobody, slack)


def save(name, **numbers):
    (HERE / f"fits/{name}.json").write_text(json.dumps(numbers))
