"""A Matérn field on triangles: its sparse precision, the readings in it, the score and the map.

The field lives on the corners of the triangles, in km on a flat map. `Mesh` holds the two matrices of the equation, the
lumped areas `C` (a diagonal) and the slopes `G`. For a range `r` and a size `σ_f`, with κ = √8 / r and τ² = 1 / (4π κ² σ_f²),

    Λ_x = τ² (κ² C + G) C⁻¹ (κ² C + G),

and evened out it is D Λ_x D, with D the prior's own standard deviation at each node over σ_f. The noise of a cast is
`noise` times a known factor per cast (one for all of them, or the restlessness of its region).
"""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from matplotlib.tri import Triangulation
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.special import kv

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
FIRST_GUESS = CONFIG["first_guess"]  # range (km), size and noise
RANGES = CONFIG["ranges"]  # km, where the fit may look
COLUMNS = 512  # of an inverse at a time
CELL = CONFIG["cell"]  # km, the cells in which casts are compared with each other
ENOUGH, NEAR = (
    CONFIG["enough"],
    CONFIG["near"],
)  # degrees of freedom for the scatter of a region, and the most cells it may take
MONTH = CONFIG["month"]  # days


class Mesh(NamedTuple):
    nodes: np.ndarray  # (N_x, 2), km
    corners: np.ndarray  # (triangles, 3)
    C: np.ndarray  # (N_x,), km²
    G: sp.csc_matrix  # (N_x, N_x)

    @property
    def edge(self):
        """The median edge, km, each triangle weighted by its area: what the open sea has, not the many small ones at a coast."""
        points = self.nodes[self.corners]
        first, second = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
        area = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
        sides = np.linalg.norm(points - np.roll(points, 1, 1), axis=2)
        order = np.argsort(sides, axis=None)
        share = np.cumsum(np.repeat(area, 3)[order])
        return float(sides.ravel()[order][np.searchsorted(share, share[-1] / 2)])


class Settings(NamedTuple):
    range: float
    size: float
    noise: float


class Said(NamedTuple):
    """What the readings say to the nodes, whatever the settings: Hᵀ W H, Hᵀ W y, yᵀ W y, N and Σ log(factor)."""

    HWH: sp.csc_matrix
    HWy: np.ndarray
    yWy: float
    count: int
    logs: float


def casts():
    """Places (km), salinity and day of the casts that we use."""
    with (
        np.load(HERE / "data/casts.npz") as file,
        np.load(HERE / "data/meshes.npz") as made,
    ):
        return (
            np.stack([made["x"], made["y"]], 1),
            file["salt"][made["rows"]],
            file["day"][made["rows"]],
        )


class Cells(NamedTuple):
    """The squares of 8 km that hold a cast."""

    of: np.ndarray  # (N,): the cell of each cast
    count: np.ndarray  # (cells,)
    middle: np.ndarray  # (cells, 2), km: the mean place of the casts in it


def cells(places):
    _, of, count = np.unique(
        np.floor(places / CELL).astype(int),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    of = of.ravel()
    return Cells(
        of, count, np.stack([np.bincount(of, places[:, k]) / count for k in (0, 1)], 1)
    )


def restless(grid, salt, keep):
    """The noise of the region of each cast: how much casts of one cell differ, pooled over the nearest cells until they
    have `ENOUGH` degrees of freedom. Only the casts in `keep` are looked at."""
    size, of = len(grid.count), grid.of[keep]
    count = np.bincount(of, minlength=size)
    mean = np.bincount(of, salt[keep], minlength=size) / np.maximum(count, 1)
    off = np.bincount(of, (salt[keep] - mean[of]) ** 2, minlength=size)
    near = cKDTree(grid.middle).query(grid.middle, NEAR)[1]
    squares, freedom = (
        np.cumsum(off[near], 1),
        np.cumsum(np.maximum(count - 1, 0)[near], 1),
    )
    last = np.minimum((freedom < ENOUGH).sum(1), NEAR - 1)
    each = np.arange(size)
    return np.sqrt((squares[each, last] + 0.05) / (freedom[each, last] + 1))[grid.of]


def by_month(grid, places, salt, day, noise):
    """One mean per cell and month, with the noise of a single cast."""
    _, of, count = np.unique(
        np.stack([grid.of, np.floor(day / MONTH)], 1),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    mean = lambda values: np.bincount(of.ravel(), values) / count
    return (
        np.stack([mean(places[:, 0]), mean(places[:, 1])], 1),
        mean(salt),
        mean(noise),
    )


def mesh(name):
    with np.load(HERE / "data/meshes.npz") as file:
        nodes, corners = file[f"v_{name}"], file[f"t_{name}"]
    return Mesh(nodes, corners, *elements(nodes, corners))


def elements(nodes, corners):
    """The areas and the slopes, added up triangle by triangle."""
    p, n = nodes[corners], len(nodes)
    e = np.stack([p[:, 2] - p[:, 1], p[:, 0] - p[:, 2], p[:, 1] - p[:, 0]], 1)
    area = np.abs(e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]) / 2
    C = np.bincount(corners.ravel(), np.repeat(area / 3, 3), n)
    slopes = np.einsum("tid,tjd->tij", e, e) / (4 * area[:, None, None])
    rows, columns = np.repeat(corners, 3, 1).ravel(), np.tile(corners, (1, 3)).ravel()
    return C, sp.csc_matrix((slopes.ravel(), (rows, columns)), (n, n))


def reads(mesh, places):
    """H: three weights a row. A place just outside of the mesh reads the nearest node."""
    found = Triangulation(*mesh.nodes.T, mesh.corners).get_trifinder()(*places.T)
    three = mesh.corners[found]
    a, b, c = (mesh.nodes[three[:, k]] for k in range(3))
    cross = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    whole = cross(b - a, c - a)
    second, third = cross(places - a, c - a) / whole, cross(b - a, places - a) / whole
    weights = np.stack([1 - second - third, second, third], 1)
    outside = found < 0
    if outside.any():
        weights[outside] = 1.0, 0.0, 0.0
        three[outside, 0] = cKDTree(mesh.nodes).query(places[outside])[1]
    rows = np.repeat(np.arange(len(places)), 3)
    return sp.csr_matrix(
        (weights.ravel(), (rows, three.ravel())), (len(places), len(mesh.nodes))
    )


def precision(mesh, reach, size):
    kappa = np.sqrt(8) / reach
    K = kappa**2 * sp.diags(mesh.C) + mesh.G
    return (K @ sp.diags(1 / mesh.C) @ K / (4 * np.pi * kappa**2 * size**2)).tocsc()


def factor(matrix):
    return splu(
        matrix,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0,
        options=dict(SymmetricMode=True),
    )


def logdet(lu):
    return float(np.log(lu.U.diagonal()).sum())


def spread(lu, H=None):
    """The standard deviations of the nodes, or of the places that `H` reads."""
    H = sp.eye(lu.shape[0], format="csr") if H is None else H
    found = []
    for first in range(0, H.shape[0], COLUMNS):
        some = H[first : first + COLUMNS]
        found.append(np.einsum("ij,ji->i", some.toarray(), lu.solve(some.toarray().T)))
    return np.sqrt(np.concatenate(found))


def prior(mesh, reach, size=1.0, even=True):
    """Λ_x, evened out or straight from the equation."""
    Q = precision(mesh, reach, size)
    if not even:
        return Q
    D = sp.diags(spread(factor(Q)) / size)
    return (D @ Q @ D).tocsc()


def listen(H, y, restless=None):
    weight = np.ones(len(y)) if restless is None else 1 / restless**2
    WH = sp.diags(weight) @ H
    return Said(
        (H.T @ WH).tocsc(),
        WH.T @ y,
        float(y @ (weight * y)),
        len(y),
        float(-np.log(weight).sum() / 2),
    )


def posterior(Q, said, noise):
    """The factor of Λ_x|y, and the mean at the nodes."""
    lu = factor((Q + said.HWH / noise**2).tocsc())
    return lu, lu.solve(said.HWy / noise**2)


def score(Q, Q_logdet, said, noise):
    """log p(y)."""
    lu, mean = posterior(Q, said, noise)
    misfit = (said.yWy - said.HWy @ mean) / noise**2
    return (
        -0.5
        * (misfit + logdet(lu) - Q_logdet + said.count * np.log(2 * np.pi * noise**2))
        - said.logs
    )


def fit(mesh, said, even=True, start=FIRST_GUESS):
    """The settings with the highest score. The size and the noise are fitted anew for each range, since only a new range
    needs a new evening out."""
    best = {}

    def loss(log_range):
        Q = prior(mesh, np.exp(log_range), 1.0, even)
        ld, n = logdet(factor(Q)), Q.shape[0]
        inner = minimize(
            lambda p: -score(Q / np.exp(2 * p[0]), ld - 2 * n * p[0], said, np.exp(p[1])),
            best["at"] if best else np.log(start[1:]), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-2),
        )  # fmt: skip
        if not best or inner.fun < best["loss"]:
            best.update(loss=inner.fun, at=inner.x)
        return inner.fun

    found = minimize_scalar(
        loss, bounds=np.log(RANGES), method="bounded", options=dict(xatol=5e-3)
    )
    return Settings(float(np.exp(found.x)), *np.exp(best["at"]).tolist()), -float(
        found.fun
    )


def matern(distance, reach):
    """The correlation of a Matérn with ν = 1."""
    u = np.sqrt(8) * np.asarray(distance) / reach
    return np.where(u < 1e-9, 1.0, u * kv(1, np.maximum(u, 1e-9)))


def save(name, table):
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits" / name).write_text(
        json.dumps(table, indent=1) + "\n", encoding="utf-8"
    )
