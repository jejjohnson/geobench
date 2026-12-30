"""One Gaussian field on the water around Baja California, written as neighbours or as patterns, and two rivals.

The box is cut into cells of `h` km; a cell is a node if more than half of it is water, and cells side by side are
linked. With the Laplacian L = D − W of these links, a range r (km), κ = √8 / r and a size σ_x (°C),

    neighbours    Λ_x = h² / (4π κ² σ_x²) (κ² I + L / h²)²                       sparse
    patterns      Λ_x⁻¹ = U diag(φ) Uᵀ,   φ_j = 4π κ² σ_x² / h² (κ² + λ_j / h²)⁻²    U, λ the eigenpairs of L

A reading is its node plus noise σ_ε. The rivals know only the straight distance d: one map with the Matérn kernel of
the same field in the open plane, σ_x² κd K₁(κd), and two such maps, one for each side of the peninsula.
Kilometres are counted from the south-west corner of the box, temperatures in °C from the mean of the readings.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.special import k1

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
SPACING = CONFIG["spacing"]  # km
SOUTH, WEST = CONFIG["south"], CONFIG["west"]  # degrees
KM = 111.32  # per degree of latitude
EAST_KM = KM * np.cos(
    np.radians(26.6)
)  # per degree of longitude, in the middle of the box
# Down the middle of the peninsula, by land, to Cabo San Lucas, and on to Cabo Corrientes: the mouth of the Gulf
PENINSULA = np.array(CONFIG["peninsula"])  # fmt: skip
CORRIENTES = np.array(CONFIG["corrientes"])
NEAR = CONFIG["near"]  # km from the coast of the peninsula


class Sea(NamedTuple):
    """The graph of the water."""

    h: float
    shape: tuple  # rows and columns of the box
    cell: (
        np.ndarray
    )  # (N_x,), the number of each node's cell, row by row from the south-west
    links: np.ndarray  # (links, 2)
    L: sp.csc_matrix  # (N_x, N_x)
    xy: np.ndarray  # (N_x, 2), the middle of each cell, km


class Seen(NamedTuple):
    """A model that has seen the readings."""

    score: float
    mean: np.ndarray  # (places,)
    sd: np.ndarray


def to_km(lon, lat):
    return (np.asarray(lon) - WEST) * EAST_KM, (np.asarray(lat) - SOUTH) * KM


def _nearest(x, y, corners):
    """The distance to a broken line, how far along it, and on which side of it (1 to the left when walking along it)."""
    p = np.stack([np.ravel(x), np.ravel(y)], axis=1).astype(float)
    a, step = corners[:-1], np.diff(corners, axis=0)
    length = np.hypot(*step.T)
    from_a = p[:, None] - a
    share = np.clip((from_a * step).sum(-1) / length**2, 0, 1)
    off = from_a - share[..., None] * step
    d = np.hypot(off[..., 0], off[..., 1])
    k, i = d.argmin(1), np.arange(len(p))
    along = np.append(0, np.cumsum(length))[k] + share[i, k] * length[k]
    left = step[k, 0] * from_a[i, k, 1] - step[k, 1] * from_a[i, k, 0] > 0
    return (v.reshape(np.shape(x)) for v in (d[i, k], along, left.astype(int)))


def _corners(points):
    return np.stack(to_km(points[:, 1], points[:, 0]), axis=1)


def side_and_distance(x, y):
    """0 for the Pacific and 1 for the Gulf, and the distance to the middle of the peninsula, km."""
    _, _, gulf = _nearest(x, y, _corners(np.concatenate([PENINSULA, CORRIENTES])))
    away, _, _ = _nearest(x, y, _corners(PENINSULA))
    return gulf, away


def along(x, y):
    """How far down the peninsula, km from its northern end in the box; the water beyond the cape gets the whole length."""
    return list(_nearest(x, y, _corners(PENINSULA)))[1]


class Nights(NamedTuple):
    sst: np.ndarray  # (nights, lat, lon), °C, NaN where not seen
    land: np.ndarray
    x: np.ndarray  # (lat, lon), km
    y: np.ndarray
    dates: list
    use: np.ndarray  # fit, test or page


def nights():
    with np.load(HERE / "data/sst.npz") as saved:
        sst = np.where(saved["sst"] == saved["missing"], np.nan, saved["sst"] / 100)
        x, y = to_km(*np.meshgrid(saved["lon"], saved["lat"]))
        return Nights(sst, saved["land"], x, y, list(saved["dates"]), saved["use"])


def cells(x, y, h):
    """The cell of each pixel, and the rows and columns of the box; −1 outside the whole cells."""
    rows, cols = int(y.max() // h), int(x.max() // h)
    i, j = np.floor(x / h).astype(int), np.floor(y / h).astype(int)
    return np.where((i >= 0) & (j >= 0) & (i < cols) & (j < rows), j * cols + i, -1), (
        rows,
        cols,
    )


def sea(land, x, y, h=SPACING):
    """The water cells that hang together, and their links."""
    cell, (rows, cols) = cells(x, y, h)
    inside = cell >= 0
    pixels = np.bincount(cell[inside], minlength=rows * cols)
    wet = np.bincount(cell[inside], ~land[inside], rows * cols) > pixels / 2
    number = np.arange(rows * cols).reshape(rows, cols)
    links = np.concatenate([
        np.stack([number[:, :-1].ravel(), number[:, 1:].ravel()], 1), np.stack([number[:-1].ravel(), number[1:].ravel()], 1),
    ])  # fmt: skip
    links = links[wet[links].all(1)]
    _, part = connected_components(_joined(links, rows * cols), False)
    kept = np.flatnonzero(wet & (part == np.bincount(part[wet]).argmax()))
    new = np.full(rows * cols, -1)
    new[kept] = np.arange(len(kept))
    links = new[links]
    links = links[(links >= 0).all(1)]
    return Sea(
        h,
        (rows, cols),
        kept,
        links,
        _laplacian(links, len(kept)),
        np.stack([kept % cols + 0.5, kept // cols + 0.5], 1) * h,
    )


def _joined(links, count):
    W = sp.coo_matrix((np.ones(len(links)), tuple(links.T)), (count, count))
    return (W + W.T).tocsr()


def _laplacian(links, count):
    W = _joined(links, count)
    return (sp.diags(np.asarray(W.sum(1)).ravel()) - W).tocsc()


def cut(sea, side):
    """The same nodes without the links between the two sides."""
    links = sea.links[side[sea.links[:, 0]] == side[sea.links[:, 1]]]
    return sea._replace(links=links, L=_laplacian(links, len(sea.cell)))


def on_nodes(sea, field, x, y):
    """(N_x,) the mean of the seen pixels of each node, NaN where there is none."""
    cell, (rows, cols) = cells(x, y, sea.h)
    use = (cell >= 0) & np.isfinite(field)
    count = np.bincount(cell[use], minlength=rows * cols)
    total = np.bincount(cell[use], field[use], rows * cols)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)[sea.cell]


def from_peninsula(sea, land, x, y):
    """(N_x,) km from the middle of a node to the nearest land of the peninsula."""
    from scipy.ndimage import label
    from scipy.spatial import cKDTree

    south = land & (
        y < (31.6 - SOUTH) * KM
    )  # below the delta of the Colorado the peninsula is a piece of its own
    parts, _ = label(south, np.ones((3, 3)))
    middle = to_km(-113.25, 28.0)
    ours = parts[
        np.unravel_index(np.hypot(x - middle[0], y - middle[1]).argmin(), x.shape)
    ]
    assert ours > 0
    # north of it, the land on the western side of the line and next to it
    _, away = side_and_distance(x, y)
    peninsula = (parts == ours) | (land & (y >= (31.6 - SOUTH) * KM) & (away < 60))
    return cKDTree(np.stack([x[peninsula], y[peninsula]], 1)).query(sea.xy)[0]


# ---- the field -------------------------------------------------------------------------------------------------------


def _factor(Q):
    """A sparse factor of a positive definite matrix, and its log determinant."""
    lu = splu(
        Q,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0,
        options=dict(SymmetricMode=True),
    )
    return lu, np.log(lu.U.diagonal()).sum()


def precision(sea, reach, size):
    """Λ_x, sparse, and its log determinant."""
    kh2 = 8 * (sea.h / reach) ** 2  # κ² h²
    root = (sea.L + kh2 * sp.identity(len(sea.cell))).tocsc()
    weight = 1 / (4 * np.pi * kh2 * size**2)
    return (weight * (root @ root)).tocsc(), 2 * _factor(root)[1] + len(
        sea.cell
    ) * np.log(weight)


def spectrum(lam, h, reach, size):
    """φ, the variance of each pattern."""
    kh2 = 8 * (h / reach) ** 2
    return 4 * np.pi * kh2 * size**2 / (kh2 + lam) ** 2


def neighbours(sea, seen, y, settings, at=()):
    """The field from its sparse precision. `seen` are the nodes with a reading, `at` the nodes to predict."""
    reach, size, noise = settings
    Q, log_det = precision(sea, reach, size)
    hits = np.zeros(len(sea.cell))
    hits[seen] = 1 / noise**2
    lu, log_det_after = _factor((Q + sp.diags(hits)).tocsc())
    pull = np.zeros(len(sea.cell))
    pull[seen] = y / noise**2
    mean = lu.solve(pull)
    fit = y @ y / noise**2 - pull @ mean
    score = 0.5 * (
        log_det - log_det_after - fit - len(y) * np.log(2 * np.pi * noise**2)
    )
    at = np.asarray(at, int)
    unit = np.zeros((len(sea.cell), len(at)))
    unit[at, np.arange(len(at))] = 1
    var = lu.solve(unit)[at, np.arange(len(at))] if len(at) else np.zeros(0)
    return Seen(score, mean[at], np.sqrt(var))


class Weights(NamedTuple):
    """What the readings say about the weights of the patterns."""

    score: float
    chol: np.ndarray  # (M, M), lower factor of Λ_w|y
    half: np.ndarray  # (M,), chol⁻¹ (S U)ᵀ y / σ_ε²


def weigh(lam, h, gram, pull, squares, count, settings):
    """From (S U)ᵀ S U, (S U)ᵀ y and yᵀ y of a night: neither the nodes nor the readings come in any more."""
    reach, size, noise = settings
    phi = spectrum(lam, h, reach, size)
    chol = np.linalg.cholesky(np.diag(1 / phi) + gram / noise**2)
    half = sl.solve_triangular(chol, pull / noise**2, lower=True)
    fit = squares / noise**2 - half @ half
    log_dets = np.log(phi).sum() + 2 * np.log(np.diag(chol)).sum()
    return Weights(
        -0.5 * (fit + log_dets + count * np.log(2 * np.pi * noise**2)), chol, half
    )


def patterns(lam, U, h, seen, y, settings, at=()):
    """The same field from its first patterns: `lam` (M,) and `U` (N_x, M)."""
    S = U[seen]
    score, chol, half = weigh(lam, h, S.T @ S, S.T @ y, y @ y, len(y), settings)
    out = sl.solve_triangular(chol, U[np.asarray(at, int)].T, lower=True)
    return Seen(score, out.T @ half, np.sqrt((out**2).sum(0)))


def kernel(d, reach, size):
    """Matérn-1, the same field in an open plane."""
    kd = np.sqrt(8) / reach * d
    return size**2 * np.where(kd > 0, kd * k1(np.maximum(kd, 1e-9)), 1.0)


def distances(a, b):
    return np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])


def straight(xy, seen, y, settings, at=()):
    """One map from the straight distance, with the full covariance of the readings."""
    reach, size, noise = settings
    K = kernel(distances(xy[seen], xy[seen]), reach, size) + noise**2 * np.eye(len(y))
    chol = np.linalg.cholesky(K)
    pull = sl.solve_triangular(chol, y, lower=True)
    score = (
        -0.5 * (pull @ pull + len(y) * np.log(2 * np.pi)) - np.log(np.diag(chol)).sum()
    )
    at = np.asarray(at, int)
    half = sl.solve_triangular(
        chol, kernel(distances(xy[seen], xy[at]), reach, size), lower=True
    )
    return Seen(
        score, half.T @ pull, np.sqrt(np.maximum(size**2 - (half**2).sum(0), 0))
    )


def enough(lam, h, reach, share):
    """How many patterns keep this share of the variance, summed over the sea."""
    phi = spectrum(lam, h, reach, 1.0)
    return int(np.searchsorted(np.cumsum(phi) / phi.sum(), share) + 1)


def predict(model, sea, side, eigen, seen, readings, settings, at=()):
    """Mean, bar and score of a model in °C. The mean of the readings is taken out first: one for the whole sea, or one
    for each side if the model is `two` or `cut`, which is the graph without the links between the sides.
    """
    at = np.asarray(at, int)
    if model == "two":
        mean, sd, score = np.full(len(at), np.nan), np.full(len(at), np.nan), 0.0
        for k in (0, 1):
            nodes, values, mine = (
                seen[side[seen] == k],
                readings[side[seen] == k],
                np.flatnonzero(side[at] == k),
            )
            if len(nodes):
                part = straight(
                    sea.xy, nodes, values - values.mean(), settings, at[mine]
                )
                mean[mine], sd[mine], score = (
                    part.mean + values.mean(),
                    part.sd,
                    score + part.score,
                )
        return Seen(score, mean, sd)
    centre = np.full(len(sea.cell), readings.mean())
    if model == "cut":
        sea = cut(sea, side)
        for k in np.unique(side[seen]):
            centre[side == k] = readings[side[seen] == k].mean()
    y = readings - centre[seen]
    if model == "patterns":
        out = patterns(*eigen, sea.h, seen, y, settings, at)
    elif model == "straight":
        out = straight(sea.xy, seen, y, settings, at)
    else:
        out = neighbours(sea, seen, y, settings, at)
    return out._replace(mean=out.mean + centre[at])
