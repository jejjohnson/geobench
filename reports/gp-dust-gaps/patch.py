"""The small patch of 22 June (every third row and column), where the true kernel still fits: how wrong is each prior?

    pixi run dvc repro reports/gp-dust-gaps/dvc.yaml:patch

The figures use the first guesses for the settings. Writes `fits/patch.json`, a row per pair (inducing places,
neighbours) and the same for a few pairs with the settings that fit the whole day, and `fits/patch.npz`, the maps of
the four that the page shows.
"""

import json

import jax.numpy as jnp
import numpy as np
from model import (
    FIRST_GUESS,
    HERE,
    HIGH,
    SOUTH,
    WEST,
    WIDE,
    choose,
    inducing,
    kernel,
    km,
    left_over,
    listen,
    patterns,
    predict,
    read,
    solve,
)
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial import cKDTree

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


PAIRS = [(M, m) for M in CONFIG["places"] for m in CONFIG["neighbours"]] + [
    (M, 0) for M in CONFIG["places_alone"]
]
AGAIN = list(CONFIG["again"])
SHOWN = CONFIG["shown"]
CLOSE, FAR = CONFIG["close"], CONFIG["far"]  # km to the nearest reading


def places(step):
    """The middles of a grid of `step` degrees, and which of them are on land."""
    lon, lat = (
        np.arange(WEST + step / 2, WEST + WIDE, step),
        np.arange(SOUTH + step / 2, SOUTH + HIGH, step),
    )
    with np.load(HERE / "data/dust.npz") as file:
        near = [
            np.abs(np.subtract.outer(one, file[name])).argmin(1)
            for one, name in ((lat, "lat"), (lon, "lon"))
        ]
        land = file["land"][np.ix_(*near)]
    return km(*np.meshgrid(lon, lat)).reshape(-1, 2), land.ravel()


class Exact:
    def __init__(self, s, x, y):
        self.s, self.x = s, x
        self.A = np.array(kernel(s, x, x)) + s["noise"] ** 2 * np.eye(len(y))
        self.L = cholesky(self.A, lower=True)
        self.v = cho_solve((self.L, True), y)
        self.logdet = 2 * np.log(np.diag(self.L)).sum()
        self.score = -0.5 * (y @ self.v + self.logdet + len(y) * np.log(2 * np.pi))

    def predict(self, there):
        s = self.s
        cross = np.asarray(kernel(s, there, self.x))
        rest = solve_triangular(self.L, cross.T, lower=True)
        return cross @ self.v, s["plume"] ** 2 + s["streak"] ** 2 - (rest**2).sum(0)


def divergence(exact, M, m):
    """KL(p ‖ p̃) of the readings, and its bound that also counts the values at the inducing places."""
    s, x, Z, N = exact.s, jnp.asarray(exact.x), jnp.asarray(inducing(M)), len(exact.x)
    near, U = choose(s, Z, x, m), patterns(s, Z, x)
    b, d = (
        np.asarray(part)
        for part in listen(s, x, U, near, x, U, left_over(s, U) + s["noise"] ** 2)
    )
    W = np.eye(N)
    row, slot = np.nonzero(np.asarray(near) >= 0)
    W[row, np.asarray(near)[row, slot]] = -b[row, slot]
    W /= np.sqrt(d)[:, None]
    V = W @ np.asarray(U)
    L_C = cholesky(np.eye(M) + V.T @ V, lower=True) if M else np.zeros((0, 0))
    G = solve_triangular(L_C, V.T, lower=True) if M else V.T
    WA = W @ exact.A
    # tr(Ã⁻¹ A) = tr(W A Wᵀ) − tr(G W A Wᵀ Gᵀ)
    trace = np.sum(WA * W) - np.sum((G @ WA) * (G @ W))
    logdet = np.log(d).sum() + 2 * np.log(np.diag(L_C)).sum()
    remainder = np.linalg.slogdet(exact.A - np.asarray(U @ U.T))[1]
    return 0.5 * (logdet - exact.logdet + trace - N), 0.5 * (
        np.log(d).sum() - remainder
    )


def compare(exact, day, pairs):
    """The two divergences of every pair, and how far its map is from the exact one."""
    s = exact.s
    there, land = places(1.0)
    there = there[~land]
    mean, variance = exact.predict(there)
    away = cKDTree(day.x).query(there)[0]
    close, gaps = away < CLOSE, away > FAR
    rows = []
    for M, m in pairs:
        Z = inducing(M)
        guess, spread = predict(s, Z, m, day.x, day.y, there)
        kl, bound = divergence(exact, M, m)
        score = solve(s, Z, day.x, day.y, choose(s, Z, day.x, m))[0]
        ratio, miss = np.sqrt(spread / variance), guess - mean
        rows.append(
            dict(
                inducing=M,
                neighbours=m,
                kl=float(kl),
                bound=float(bound),
                score=float(score),
            )
        )
        rows[-1] |= dict(
            close=rms(miss[close]),
            gaps=rms(miss[gaps]),
            bar_close=float(ratio[close].mean()),
            bar_gaps=float(ratio[gaps].mean()),
        )
        print({name: round(value, 4) for name, value in rows[-1].items()}, flush=True)
    return {
        "score": float(exact.score),
        "places_close": int(close.sum()),
        "places_gaps": int(gaps.sum()),
        "rows": rows,
    }


if __name__ == "__main__":
    day, s = read(22, every=3), FIRST_GUESS
    exact = Exact(s, day.x, day.y)
    sums = {"readings": len(day.y), "mean": day.mean} | compare(exact, day, PAIRS)

    there, land = places(0.5)
    maps = {"land": land}
    maps["exact"], variance = exact.predict(there)
    maps["exact_bar"] = np.sqrt(variance)
    for name, (M, m) in SHOWN.items():
        maps[name], variance = predict(s, inducing(M), m, day.x, day.y, there)
        maps[name + "_bar"] = np.sqrt(np.maximum(variance, 0))
        sums[name] = {
            "largest_miss": float(np.abs(maps[name] - maps["exact"])[~land].max())
        }
        print(name, sums[name])
    np.savez_compressed(
        HERE / "fits/patch.npz",
        **{
            name: one.astype(bool if name == "land" else np.float32)
            for name, one in maps.items()
        },
    )

    fits = json.loads((HERE / "fits/settings.json").read_text())
    fitted = next(
        row["settings"] for row in fits if (row["way"], row["day"]) == ("both", 22)
    )
    sums["fitted"] = compare(Exact(fitted, day.x, day.y), day, AGAIN)
    (HERE / "fits/patch.json").write_text(json.dumps(sums, indent=1) + "\n")
