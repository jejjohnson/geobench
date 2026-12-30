"""Compare the shortcuts of `model.py` with the dense covariance on a small grid. Prints the largest differences.

pixi run python reports/gp-trend-season-space/check.py
"""

import numpy as np
import pandas as pd
from model import LINE, OFF, START, Solved, distances, parts


SEEN, PLACES, SEED = 24, 6, 0


def largest(a, b):
    return float(np.abs(np.asarray(a).ravel() - np.asarray(b).ravel()).max())


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    boxes = pd.DataFrame(
        dict(lon=rng.uniform(-5, 36, PLACES), lat=rng.uniform(31, 45, PLACES))
    )
    t, distance = np.arange(SEEN + 6) / 12, distances(boxes)
    lag, Y, N = np.abs(t[:, None] - t), rng.normal(size=(SEEN, PLACES)), SEEN * PLACES
    middle, old = t - t[:SEEN].mean(), slice(None, SEEN)
    s = {**OFF, **START, "noise": 0.3}
    trend, years, season, fast, _ = parts(s, lag)
    for name, line in (("sum", None), ("with a line", middle)):
        solved = Solved(
            s, lag[old, old], distance, Y, None if line is None else line[old]
        )
        L = np.kron(middle, np.ones(PLACES))
        whole = (
            np.kron(trend + years + season, solved.S_slow)
            + np.kron(fast, solved.S_fast)
            + (0 if line is None else LINE**2 * np.outer(L, L))
        )
        A, cross = whole[:N, :N], whole[N:, :N]
        score = -0.5 * (
            Y.ravel() @ np.linalg.solve(A, Y.ravel())
            + np.linalg.slogdet(A)[1]
            + N * np.log(2 * np.pi)
        )
        guess, sd = solved.forecast(
            lag[SEEN:, old], None if line is None else line[SEEN:]
        )
        out = dict(
            score=largest(solved.score, score),
            forecast=largest(guess, cross @ np.linalg.solve(A, Y.ravel())),
        )
        out["forecast_sd"] = largest(
            sd**2, np.diag(whole[N:, N:] - cross @ np.linalg.solve(A, cross.T))
        )
        exact = solved.gradient()
        step = lambda k, h: (
            Solved(
                {**s, k: s[k] * np.exp(h)}, lag[old, old], distance, Y, solved.line
            ).score
        )  # noqa: B023, E731
        out["gradient"] = max(
            abs((step(k, 1e-5) - step(k, -1e-5)) / 2e-5 - exact[k]) for k in START
        )
        if line is None:
            C, over, where = (
                np.kron(trend[old, old], solved.S_slow),
                rng.normal(size=(2, SEEN)),
                rng.normal(size=(3, PLACES)),
            )
            after, contrast = C - C @ np.linalg.solve(A, C), np.kron(over, where)
            warm, warm_sd = solved.warming(over, where)
            out["trend_variance"] = largest(
                solved.variance(solved.K_trend, np.diag(solved.K_trend)), np.diag(after)
            )
            out["warming"] = largest(warm, contrast @ C @ np.linalg.solve(A, Y.ravel()))
            out["warming_sd"] = largest(
                warm_sd**2, np.diag(contrast @ after @ contrast.T)
            )
        print(name, {k: f"{v:.1e}" for k, v in out.items()})
        assert (
            max(v for k, v in out.items() if k != "gradient") < 1e-8
            and out["gradient"] < 1e-4
        ), name
