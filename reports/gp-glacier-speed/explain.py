"""The page's steps in numbers: writes `fits/explain.json`.

- How uneven the three matrices are that one could solve with, for finer and finer Z, and what single precision does.
- How far gradient steps come for the mean, in the raw and in the whitened values.
- The bound for finer and finer Z, on all readings, and on a hundred pairs of 2021 where the exact GP is the judge.
"""

import json

import numpy as np
from model import (
    HERE,
    exact,
    factors,
    grid,
    k_t,
    k_x,
    load,
    noise,
    predict,
    prior_var,
    rows,
    saved_settings,
    solve,
    summarise,
)
from scipy.linalg import (
    LinAlgError,
    cho_solve,
    cholesky,
    eigh,
    eigvalsh,
    solve_triangular,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


GRIDS = CONFIG["grids"]
STEPS = np.unique(np.rint(np.geomspace(*CONFIG["steps"])).astype(int))
CLIMB = CONFIG["climb"]
YEAR, PAIRS, PLACES = CONFIG["year"], CONFIG["pairs"], CONFIG["places"]


def ratio(A):
    ends = eigvalsh(A)[[0, -1]]
    return float(ends[1] / ends[0])


def single(settings, Z, data, x, t):
    """Error of the map, %, if everything after the kernel is in single precision: raw and whitened."""
    # numbers below 1e-18 count as zero: the processor is very slow with the smallest ones of single precision
    f4 = lambda A: np.where(np.abs(A) < 1e-18, 0, A).astype(np.float32)
    Zs = [part.ravel() for part in np.meshgrid(*Z, indexing="ij")]
    K = lambda a, s: k_x(settings, a, Zs[0]) * k_t(settings, s, Zs[1])
    K_ZZ, D = f4(K(*Zs)), f4(noise(settings, data))
    raw, small = np.zeros_like(K_ZZ), 1e-6 * f4(np.diag(np.diag(K_ZZ)))
    white, b_raw, b_white = (
        np.eye(len(K_ZZ), dtype="f4"),
        np.zeros(len(K_ZZ), "f4"),
        np.zeros(len(K_ZZ), "f4"),
    )
    # each factor of K_ZZ alone, in single precision too
    L = [
        cholesky(f4(part) + 1e-6 * f4(np.diag(np.diag(part))), lower=True)
        for part in (k_x(settings, Z[0], Z[0]), k_t(settings, Z[1], Z[1]))
    ]
    half = lambda x, t: rows(
        [
            solve_triangular(l, f4(k).T, lower=True).T
            for l, k in zip(
                L, (k_x(settings, x, Z[0]), k_t(settings, t, Z[1])), strict=True
            )
        ]
    )
    for at in np.array_split(np.arange(len(D)), 40):
        K_XZ, U = f4(K(data.x[at], data.t[at])), f4(half(data.x[at], data.t[at]))
        y = f4(data.y[at]) / D[at]
        raw += K_XZ.T @ (K_XZ / D[at, None])
        white += U.T @ (U / D[at, None])
        b_raw += K_XZ.T @ y
        b_white += U.T @ y
    truth = predict(settings, Z, *solve(summarise(settings, Z, data))[:2], x, t)[0]
    out = {}
    for name, A, b, there in (
        ("raw", K_ZZ + small + raw, b_raw, lambda: f4(K(x, t))),
        ("whitened", white, b_white, lambda: half(x, t)),
    ):
        try:
            error = there() @ cho_solve((cholesky(A, lower=True), True), b) - truth
            out[name] = float(np.sqrt(np.mean(error**2)))
        except LinAlgError:
            out[name] = None
    return out


def uneven(settings, data, where):
    out = []
    for every in GRIDS:
        Z = grid(*every)
        L, B = (
            factors(settings, Z),
            summarise(settings, Z, data).G + np.eye(len(Z[0]) * len(Z[1])),
        )
        L_ZZ = np.kron(*L)
        half = solve_triangular(L_ZZ, B, lower=True, trans="T")
        curve = solve_triangular(L_ZZ, half.T, lower=True, trans="T")
        K = [ratio(part @ part.T) for part in L]
        out.append(
            dict(
                every=every,
                M=len(B),
                K_ZZ=K[0] * K[1],
                C=ratio(L_ZZ @ B @ L_ZZ.T),
                raw=ratio((curve + curve.T) / 2),
                B=ratio(B),
                single=single(settings, Z, data, *where),
            )
        )
        print(out[-1], flush=True)
    return out


def climb(settings, data, every):
    """Nats below the best bound after k gradient steps for the mean, from zero, with the largest safe step size.

    The bound is a parabola in the mean, so the steps have a closed form along the eigenvectors of its curvature.
    """
    Z = grid(*every)
    sums = summarise(settings, Z, data)
    B, L_ZZ = sums.G + np.eye(len(sums.b)), np.kron(*factors(settings, Z))
    out = dict(every=every, M=len(B), steps=STEPS.tolist())
    inverse = solve_triangular(L_ZZ, np.eye(len(B)), lower=True)
    # in u the curvature is L⁻ᵀ B L⁻¹ and the slope at zero is L⁻ᵀ b
    for name, A, b in (
        ("raw", inverse.T @ B @ inverse, inverse.T @ sums.b),
        ("whitened", B, sums.b),
    ):
        size, v = eigh((A + A.T) / 2)
        gap = 0.5 * (v.T @ b) ** 2 / size
        out[name] = [
            float(
                (gap * np.exp(2 * k * np.log1p(-size / size[-1] * (1 - 1e-12)))).sum()
            )
            for k in STEPS
        ]
        out[f"{name}_start"] = float(gap.sum())
    return out


def finer(settings, data):
    out = []
    for every in GRIDS:
        Z = grid(*every)
        sums = summarise(settings, Z, data)
        out.append(
            dict(
                every=every,
                M=len(sums.b),
                bound=float(solve(sums)[2]),
                lost=float(sums.lost),
            )
        )
    return out


def judged(settings, data):
    """A hundred pairs of one year, with the exact GP next to every Z."""
    rng = np.random.default_rng(CONFIG["seed_judged"])
    pairs = np.unique(data.pair[np.floor(data.t) == YEAR])
    part = data.take(np.isin(data.pair, rng.choice(pairs, PAIRS, replace=False)))
    x, t = rng.uniform(0, 48, PLACES), rng.uniform(YEAR, YEAR + 1, PLACES)
    score, mean, var = exact(settings, part, x, t)
    out = dict(
        N=len(part.y), score=float(score), bar=float(np.sqrt(var).mean()), rows=[]
    )
    for every in GRIDS:
        Z = grid(*every)
        L_B, m_w, bound = solve(summarise(settings, Z, part))
        mu, v = predict(settings, Z, L_B, m_w, x, t)
        out["rows"].append(
            dict(
                every=every,
                M=len(m_w),
                gap=float(score - bound),
                rms=float(np.sqrt(np.mean((mu - mean) ** 2))),
                bar=float(np.sqrt(v).mean()),
            )
        )
    return out


if __name__ == "__main__":
    data, usual = load()
    settings = saved_settings()
    rng = np.random.default_rng(CONFIG["seed_main"])
    where = rng.uniform(0, 48, PLACES), rng.uniform(2014, 2025, PLACES)
    said = dict(
        uneven=uneven(settings, data, where),
        climb=[climb(settings, data, every) for every in CLIMB],
        finer=finer(settings, data),
        judged=judged(settings, data),
    )
    said["numbers"] = dict(
        N=len(data.y),
        pairs=len(np.unique(data.pair)),
        groups=float((1 / data.group).sum()),
        sd=float(data.y.std()),
        usual=usual.tolist(),
        prior=float(np.sqrt(prior_var(settings, np.zeros(1))[0])),
    )
    (HERE / "fits/explain.json").write_text(json.dumps(said, indent=1))
    print(json.dumps({k: said[k] for k in ("finer", "judged", "numbers")}))
    for way in said["climb"]:
        print(
            way["M"],
            [
                (k, round(a, 2), round(b, 2))
                for k, a, b in zip(
                    way["steps"], way["raw"], way["whitened"], strict=True
                )
            ][::8],
        )
