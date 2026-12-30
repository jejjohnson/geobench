"""The glacier's speed as a Gaussian process, and its summary at a few hundred places.

A reading is y = 100 (speed / usual speed of the place − 1), in percent, at x km inland and in the year t. Its prior is
a Gaussian field with the kernel

    k = a(x) a(x') ρ(|x − x'| / ℓ_x) ρ(|t − t'| / ℓ_t),    a(x) = σ_f exp(−x / λ),    ρ(r) = (1 + √3 r) exp(−√3 r),

and the noise of reading n has the variance N_g (σ_ε² + c² e_n²): e_n is the error that the provider gives for the pair
of images, and N_g counts the readings of the same pair in the same 5 km, which share their error. Settings are the
array (σ_f, λ, ℓ_x, ℓ_t, σ_ε, c) in %, km, km, years, %, and without a unit.

The places Z are a grid, so K_ZZ = K_x ⊗ K_t, and a row of U = K_XZ L_ZZ⁻ᵀ is the product u_x ⊗ u_t.
"""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
YEAR, EPOCH = 365.25, 1970.0
SHARE = CONFIG["share"]  # places in 5 km, whose readings of one pair share their error
NEAR, FAR = (
    CONFIG["near_days"] / YEAR,
    CONFIG["far"],
)  # a reading is dropped if it is more than FAR errors from the median within NEAR years
SMALL = CONFIG["small"]  # %, the size of the small detail in that rule
JITTER = CONFIG["jitter"]  # times the prior variance, in each factor of K_ZZ
HIDDEN = CONFIG["hidden"]  # days, the length of a hidden window
SPAN, LENGTH = CONFIG["span"], CONFIG["length"]  # years, km
START = np.array(CONFIG["start"])  # %, km, km, years, %, —


class Readings(NamedTuple):
    x: np.ndarray  # km inland
    t: np.ndarray  # year
    y: np.ndarray  # % of the usual speed
    var: np.ndarray  # %², the provider's part of the noise, before the groups
    group: np.ndarray  # readings that share their error with this one, itself included
    pair: np.ndarray
    place: np.ndarray

    def take(self, rows):
        return Readings(*(part[rows] for part in self))


def groups(pair, place):
    """A number for each group: the readings of one pair within 5 km, which share their error."""
    return pair.astype(np.int64) * 100 + place // SHARE


def group_sizes(pair, place):
    """For each reading, how many readings share its error."""
    _, which, size = np.unique(
        groups(pair, place), return_inverse=True, return_counts=True
    )
    return size[which].astype(float)


def split(hide, radar=False):
    """The readings that are not hidden, the hidden ones, which of these are false matches, and the usual speeds.

    `hide(t, pair)` says which readings are hidden. They don't help to find the usual speed of a place (m per year), and
    not to find the false matches among the others. A hidden false match is one that is far from all readings around it.
    """
    with np.load(HERE / "data/speed.npz") as data:
        saved = {name: data[name] for name in data.files}
    pair, place, speed = saved["pair"], saved["place"].astype(int), saved["speed"]
    t = EPOCH + saved["day"][pair] / YEAR
    is_radar = np.char.startswith(saved["names"], "S1")[saved["satellite"]][pair]
    hidden = hide(t, pair)
    seen = ~is_radar & ~hidden
    usual = np.array(
        [np.median(speed[(place == p) & seen]) for p in range(place.max() + 1)]
    )
    y = 100 * (speed / usual[place] - 1.0)
    var = (100 * saved["error"][pair] / usual[place]) ** 2

    def readings(rows):
        parts = (saved["inland"][place], t, y.astype(float), var.astype(float))
        sizes = group_sizes(pair[rows], place[rows])
        return Readings(*(part[rows] for part in parts), sizes, pair[rows], place[rows])

    fine = lambda rows: near_the_others(t[rows], y[rows], var[rows], place[rows])
    ours = is_radar == radar
    rows, every = np.flatnonzero(ours & ~hidden), np.flatnonzero(ours)
    test = np.flatnonzero(ours & hidden)
    false = ~fine(every)[hidden[every]] if len(test) else np.zeros(0, bool)
    return readings(rows[fine(rows)]), readings(test), false, usual


def load(radar=False):
    """The readings of the optical satellites (or of the radar), and the usual speed of each place in m per year."""
    data, _, _, usual = split(lambda t, pair: np.zeros(len(t), bool), radar)
    return data, usual


def in_window(start, end):
    """Hides every pair of images that touches the time from start to end."""
    with np.load(HERE / "data/speed.npz") as saved:
        half = saved["apart"] / 2 / YEAR
    return lambda t, pair: (t + half[pair] > start) & (t - half[pair] < end)


def windows():
    """45 days a year, with a start between the middle of March and the middle of August."""
    days = np.random.default_rng(CONFIG["seed_windows"]).uniform(74, 227, 11)
    return [
        (year + a / YEAR, year + (a + HIDDEN) / YEAR)
        for year, a in zip(range(2014, 2025), days, strict=True)
    ]


def one_in_ten(t, pair):
    """Hides a tenth of the pairs, anywhere in time."""
    pairs = np.unique(pair)
    return np.isin(
        pair,
        np.random.default_rng(CONFIG["seed_one_in_ten"]).choice(
            pairs, len(pairs) // 10, replace=False
        ),
    )


def one_of_each_group(data, seed=CONFIG["seed_one_of_each_group"]):
    """One reading of each group, so that their errors are independent. The settings are fitted to these."""
    order = np.random.default_rng(seed).permutation(len(data.y))
    _, first = np.unique(groups(data.pair, data.place)[order], return_index=True)
    part = data.take(np.sort(order[first]))
    return part._replace(group=np.ones(len(part.y)))


def near_the_others(t, y, var, place):
    """False for a reading that is far from the median of its place within a month to each side (a false match)."""
    keep = np.zeros(len(y), bool)
    for p in np.unique(place):
        rows = np.flatnonzero(place == p)
        rows = rows[np.argsort(t[rows], kind="stable")]
        low, high = (
            np.searchsorted(t[rows], t[rows] - NEAR),
            np.searchsorted(t[rows], t[rows] + NEAR, side="right"),
        )
        middle = np.array(
            [np.median(y[rows[a:b]]) for a, b in zip(low, high, strict=True)]
        )
        keep[rows] = np.abs(y[rows] - middle) < FAR * np.hypot(
            SMALL, np.sqrt(var[rows])
        )
    return keep


def noise(settings, data):
    return data.group * (settings[4] ** 2 + settings[5] ** 2 * data.var)


def k_x(settings, a, b):
    size, fade, reach = settings[:3]
    return (
        size**2
        * np.exp(-(a[:, None] + b[None]) / fade)
        * matern(np.abs(a[:, None] - b[None]) / reach, 1.0)
    )


def k_t(settings, a, b):
    return matern(np.abs(a[:, None] - b[None]) / settings[3], 1.0)


def prior_var(settings, x):
    return settings[0] ** 2 * np.exp(-2 * x / settings[1])


def grid(every_km, every_days):
    """The places Z: a grid that covers the line and the years. Returns its two axes."""
    return tuple(
        np.linspace(a, b, int(np.ceil((b - a) / step)) + 1)
        for a, b, step in ((0.0, LENGTH, every_km), (*SPAN, every_days / YEAR))
    )


def factors(settings, Z):
    """L_x and L_t with L_x L_xᵀ = K_x and L_t L_tᵀ = K_t: L_ZZ = L_x ⊗ L_t."""
    K = k_x(settings, Z[0], Z[0]), k_t(settings, Z[1], Z[1])
    return tuple(
        cholesky(part + JITTER * np.diag(np.diag(part)), lower=True) for part in K
    )


def features(settings, Z, L, x, t):
    """The two halves of U: a row of U is their Kronecker product."""
    return (
        solve_triangular(L[0], k_x(settings, Z[0], x), lower=True).T,
        solve_triangular(L[1], k_t(settings, Z[1], t), lower=True).T,
    )


def rows(halves):
    """U itself, (N, M)."""
    return (halves[0][:, :, None] * halves[1][:, None, :]).reshape(len(halves[0]), -1)


class Sums(NamedTuple):
    """All that the bound needs from the readings."""

    G: np.ndarray  # Uᵀ D⁻¹ U, (M, M)
    b: np.ndarray  # Uᵀ D⁻¹ y, (M,)
    fit: float  # yᵀ D⁻¹ y
    logs: float  # Σ log(2π σ_n²)
    lost: float  # Σ v_n^⊥ / σ_n²


def summarise(settings, Z, data):
    """One place of the line at a time: U is u_x ⊗ U_t there, so its part of G is (u_x u_xᵀ) ⊗ (U_tᵀ D⁻¹ U_t)."""
    L, D = factors(settings, Z), noise(settings, data)
    m_x, m_t = len(Z[0]), len(Z[1])
    along, inside, b, through = [], [], np.zeros((m_x, m_t)), 0.0
    for p in np.unique(data.place):
        at = np.flatnonzero(data.place == p)
        u_x, U_t = features(settings, Z, L, data.x[at[:1]], data.t[at])
        u_x, weighted = u_x[0], U_t / D[at, None]
        along.append(np.outer(u_x, u_x).ravel())
        inside.append((U_t.T @ weighted).ravel())
        b += np.outer(u_x, weighted.T @ data.y[at])
        through += (u_x @ u_x) * (weighted * U_t).sum()
    G = (
        (np.array(along).T @ np.array(inside))
        .reshape(m_x, m_x, m_t, m_t)
        .transpose(0, 2, 1, 3)
        .reshape(m_x * m_t, -1)
    )
    lost = (prior_var(settings, data.x) / D).sum() - through
    return Sums(G, b.ravel(), (data.y**2 / D).sum(), np.log(2 * np.pi * D).sum(), lost)


def solve(sums):
    """L_B with L_B L_Bᵀ = B = I + G, the mean m_w = B⁻¹ b of the best q(w) = 𝒩(m_w, B⁻¹), and the bound it reaches."""
    L_B = cholesky(np.eye(len(sums.b)) + sums.G, lower=True)
    c = solve_triangular(L_B, sums.b, lower=True)
    bound = -0.5 * (
        sums.fit - c @ c + sums.logs + 2 * np.log(np.diag(L_B)).sum() + sums.lost
    )
    return L_B, solve_triangular(L_B.T, c, lower=False), bound


def predict(settings, Z, L_B, m_w, x, t):
    """Mean and variance of q(f) at places (x, t)."""
    U = rows(features(settings, Z, factors(settings, Z), x, t))
    half = solve_triangular(L_B, U.T, lower=True)
    # k − u uᵀ + u B⁻¹ uᵀ
    return U @ m_w, prior_var(settings, x) - (U**2).sum(1) + (half**2).sum(0)


def exact(settings, data, x, t):
    """The exact GP: score, and mean and variance at (x, t). N³, for a few thousand readings."""
    full = lambda a, s, b, r: k_x(settings, a, b) * k_t(settings, s, r)
    L = cholesky(
        full(data.x, data.t, data.x, data.t) + np.diag(noise(settings, data)),
        lower=True,
    )
    c = solve_triangular(L, data.y, lower=True)
    score = -0.5 * (c @ c) - np.log(np.diag(L)).sum() - 0.5 * len(c) * np.log(2 * np.pi)
    half = solve_triangular(L, full(data.x, data.t, x, t), lower=True)
    return score, half.T @ c, prior_var(settings, x) - (half**2).sum(0)


def saved_settings(name="settings"):
    return np.array(json.loads((HERE / "fits/settings.json").read_text())[name])
