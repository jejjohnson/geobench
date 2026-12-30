"""How far a prior made of waves is from the kernel that was meant, on patches that are small enough for the kernel.

One hour (195 readings, two dimensions, three kernels) and twelve hours (2,188 readings, three dimensions), with the
first guesses for the settings. Writes `fits/compare.json`: for each number of features the nats lost, KL(p ‖ p̃) of the
readings, how far the map is off (root mean square over a grid, hPa) and the mean error bar.
"""

import json
from math import gamma, pi, prod

import numpy as np
from fit import HALF_WIDTHS, MODES
from model import CENTRE, GUESS, HERE, Fixed, flat, lengths, matern, readings
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.kernels import squared_distances
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


NU = CONFIG["nu"]
SHAPE = dict(rbf=lambda r: np.exp(-(r**2) / 2), m52=matern, m12=lambda r: np.exp(-r))
HOUR, HALF_DAY = CONFIG["hour"], CONFIG["half_day"]
IN_2D = [(m, m) for m in CONFIG["in_2d"]]
IN_3D = [MODES[m] if isinstance(m, str) else m for m in CONFIG["in_3d"]]
SIZE, NOISE = GUESS["size"], GUESS["noise"]


def density(kind, w):
    """The spectral density for a size and lengthscales of one, at the waves w (J, D)."""
    D, nu, long = w.shape[1], NU[kind], (w**2).sum(axis=1)
    if nu is None:
        return (2 * pi) ** (D / 2) * np.exp(-long / 2)
    return (
        2**D
        * pi ** (D / 2)
        * gamma(nu + D / 2)
        * (2 * nu) ** nu
        / gamma(nu)
        * (2 * nu + long) ** (-nu - D / 2)
    )


def fixed(kind, x, modes):
    waves = Fixed((np.array(HALF_WIDTHS) / lengths(GUESS))[: x.shape[1]], modes)
    return SIZE * waves.bare(x) * np.sqrt(density(kind, waves.w))


def drawn(kind, J, D, rng, orthogonal=False):
    """J waves from the spectral density. Orthogonal: groups of D waves at right angles (Yu et al., 2016)."""
    w = rng.normal(size=(J, D))
    if orthogonal:
        groups = np.linalg.qr(rng.normal(size=(-(-J // D), D, D)))[0].reshape(-1, D)[:J]
        w = groups * np.linalg.norm(w, axis=1, keepdims=True)
    if NU[kind]:
        w /= np.sqrt(rng.chisquare(2 * NU[kind], size=(J, 1)) / (2 * NU[kind]))
    return w


def random(kind, x, F, rng, how="pairs"):
    """F features: F / 2 waves as a cosine and a sine each, or F waves as one cosine with a random phase."""
    if how == "phases":
        w = drawn(kind, F, x.shape[1], rng)
        return SIZE * np.sqrt(2 / F) * np.cos(x @ w.T + rng.uniform(0, 2 * pi, F))
    w = drawn(kind, F // 2, x.shape[1], rng, how == "orthogonal")
    return (
        SIZE
        * np.sqrt(2 / F)
        * np.concatenate([np.cos(x @ w.T), np.sin(x @ w.T)], axis=1)
    )


def posterior(A, cross, prior, y):
    factor = cho_factor(A, lower=True)
    solved = cho_solve(factor, cross.T)
    return (
        factor,
        2 * np.log(np.diag(factor[0])).sum(),
        solved.T @ y,
        np.sqrt(np.maximum(prior - (cross * solved.T).sum(axis=1), 0)),
    )


def study(kind, where, y, grid, modes, features, rolls, ways=()):
    scale = lengths(GUESS, where.shape[1])
    x, new, N = where / scale, grid / scale, len(y)
    eye = NOISE**2 * np.eye(N)
    K = SIZE**2 * SHAPE[kind](np.sqrt(squared_distances(x, x)))
    _, logdet, mean, sd = posterior(
        K + eye, SIZE**2 * SHAPE[kind](np.sqrt(squared_distances(new, x))), SIZE**2, y
    )
    counts = np.maximum(np.linalg.eigvalsh(K), 0)

    def lost(both):
        U, U_new = both[:N], both[N:]
        factor, logdet_waves, m, s = posterior(
            U @ U.T + eye, U_new @ U.T, (U_new**2).sum(axis=1), y
        )
        nats = 0.5 * (np.trace(cho_solve(factor, K + eye)) - N + logdet_waves - logdet)
        return [
            nats,
            np.sqrt(np.mean((m - mean) ** 2)),
            s.mean(),
            (U**2).sum(axis=1).mean(),
        ]

    both, rng = np.concatenate([x, new]), np.random.default_rng(CONFIG["seed"])
    out = dict(
        readings=N,
        directions=float((counts / (counts + NOISE**2)).sum()),
        bar=float(sd.mean()),
    )
    out["fixed"] = [[prod(m), *map(float, lost(fixed(kind, both, m)))] for m in modes]
    out["random"] = [
        [
            F,
            *np.mean(
                [lost(random(kind, both, F, rng)) for _ in range(rolls)], axis=0
            ).tolist(),
        ]
        for F in features
    ]
    for how in ways:
        out[how] = [
            [
                F,
                *np.mean(
                    [lost(random(kind, both, F, rng, how)) for _ in range(rolls)],
                    axis=0,
                ).tolist(),
            ]
            for F in features
        ]
    return out


if __name__ == "__main__":
    where, hpa, _ = readings()
    y, hour = hpa - hpa.mean(), where[:, 2] + CENTRE
    lat, lon = np.meshgrid(
        np.arange(23, 60, 2.0), np.arange(-179, -120, 3.0), indexing="ij"
    )
    grid = np.stack(
        [*flat(lat.ravel(), lon.ravel()), np.full(lat.size, 90 - CENTRE)], axis=1
    )
    one, half = hour == HOUR, (hour >= HALF_DAY[0]) & (hour < HALF_DAY[1])
    out = {
        kind: study(
            kind,
            where[one, :2],
            y[one],
            grid[:, :2],
            IN_2D,
            (8, 16, 36, 64, 120, 256, 484, 1024, 4096),
            20,
            ("phases", "orthogonal"),
        )
        for kind in NU
    }
    out["half_day"] = study(
        "m52", where[half], y[half], grid, IN_3D, [prod(m) for m in IN_3D], 2
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/compare.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, one in out.items():
        print(
            name,
            {
                k: v if np.isscalar(v) else [np.round(r, 3).tolist() for r in v]
                for k, v in one.items()
            },
        )
