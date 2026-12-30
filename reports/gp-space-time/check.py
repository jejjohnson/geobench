"""Compare the shortcuts of `model.py` with dense matrices on a small case. Prints the largest differences.

pixi run python reports/gp-space-time/check.py
"""

import numpy as np
import pandas as pd
from model import Solved, Tracks, laplacian, nodes


SEED, NX, NY, NT, N, PASSES = 0, 6, 5, 4, 60, 8


def largest(a, b):
    return float(np.abs(np.asarray(a).ravel() - np.asarray(b).ravel()).max())


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    of, days = rng.integers(0, PASSES, N), rng.uniform(0, 9, PASSES)
    table = pd.DataFrame(
        {
            "x": rng.uniform(0, 250, N),
            "z": rng.uniform(0, 200, N),
            "day": days[of],
            "pass": of,
            "y": rng.normal(size=N),
        }
    )
    s = {"range": 140.0, "size": 1.3, "memory": 6.0, "offset": 0.4, "noise": 0.3}
    for still in (False, True):
        solved = Solved(s, Tracks(table, nt=NT, still=still, nx=NX, ny=NY))
        kappa, L = (
            np.sqrt(8) / s["range"],
            np.kron(laplacian(NX), np.eye(NY)) + np.kron(np.eye(NX), laplacian(NY)),
        )
        a = kappa**2 * np.eye(NX * NY) + L / 50**2
        S = np.linalg.inv(50**2 / (4 * np.pi * kappa**2 * s["size"] ** 2) * a @ a)
        steps = np.arange(NT)
        K = (
            S
            if still
            else np.kron(np.exp(-3 * np.abs(steps[:, None] - steps) / s["memory"]), S)
        )
        place, t = (
            nodes(table["x"], table["z"], nx=NX, ny=NY).toarray(),
            table["day"].to_numpy() / 3,
        )
        hats = np.clip(1 - np.abs(t[:, None] - steps), 0, None)
        A = place if still else np.einsum("nt,ns->nts", hats, place).reshape(N, -1)
        C, y = (
            A @ K @ A.T
            + s["offset"] ** 2 * (of[:, None] == of)
            + s["noise"] ** 2 * np.eye(N),
            table["y"].to_numpy(),
        )
        w = np.linalg.solve(C, y)
        mean, after = K @ A.T @ w, K - K @ A.T @ np.linalg.solve(C, A @ K)
        guess, sd = solved.sea(table["x"], table["z"], table["day"])
        out = dict(
            score=largest(
                solved.score,
                -0.5 * (y @ w + np.linalg.slogdet(C)[1] + N * np.log(2 * np.pi)),
            ),
            mean=largest(solved.mean, mean),
            reading=largest(guess, A @ mean),
            sd=largest(sd**2, np.diag(A @ after @ A.T)),
        )
        out["offsets"] = largest(
            solved.offsets(),
            [s["offset"] ** 2 * w[of == p].sum() for p in np.unique(of)],
        )
        print("still" if still else "in time", {k: f"{v:.1e}" for k, v in out.items()})
        assert max(out.values()) < 1e-8
