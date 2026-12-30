"""Settings from the profile or from the restricted likelihood: made-up summers with a known depth.

The size can be found by algebra, so a grid over the reach and the noise's share is enough.

    pixi run dvc repro reports/gp-ocean-warming/dvc.yaml:settings
"""

import json

import numpy as np
from model import HERE, YEARS, as_depth, columns, gls, matern, readings, record, summers

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SEED, DRAWS = CONFIG["seed"], CONFIG["draws"]
REACHES, SHARES = (
    np.exp(np.linspace(*np.log(CONFIG["reaches"][:2]), CONFIG["reaches"][2])),
    np.exp(np.linspace(*np.log(CONFIG["shares"][:2]), CONFIG["shares"][2])),
)


def both(Y, B, t):
    """For each column of Y the slope, its error bar and the size, with the settings of either likelihood."""
    n, p = B.shape
    best = {
        way: (np.full(Y.shape[1], -np.inf), np.zeros((4, Y.shape[1])))
        for way in ("profile", "restricted")
    }
    for reach in REACHES:
        R = np.asarray(matern(t, t, 1.0, reach))
        for share in SHARES:
            A = R + share * np.eye(n)
            L = np.linalg.cholesky(A)
            b, w = np.linalg.solve(L, B), np.linalg.solve(L, Y)
            F = b.T @ b
            beta = np.linalg.solve(F, b.T @ w)
            rss, half, extra, slope = (
                ((w - b @ beta) ** 2).sum(0),
                np.log(np.diag(L)).sum(),
                0.5 * np.linalg.slogdet(F)[1],
                np.linalg.inv(F)[1, 1],
            )
            for way, free in (("profile", n), ("restricted", n - p)):
                value = (
                    -0.5 * free * np.log(rss / free)
                    - half
                    - (extra if way == "restricted" else 0)
                )
                top, kept = best[way]
                new = value > top
                top[new] = value[new]
                kept[:, new] = np.stack(
                    [
                        beta[1],
                        np.sqrt(rss / free * slope),
                        np.sqrt(rss / free),
                        np.full(len(rss), reach),
                    ]
                )[:, new]
    return {way: kept for way, (_, kept) in best.items()}


if __name__ == "__main__":
    d = summers(record())
    size, reach, noise = json.loads((HERE / "fits/summers.json").read_text())["models"][
        "heat"
    ]["theta"]
    s, rng, out = (
        YEARS.index(2016),
        np.random.default_rng(SEED),
        dict(truth=[size, reach, noise], rows=[]),
    )
    for n in (20, 30, 45, 92):
        B, t = columns(d, s)[:n], d["t"][:n]
        A = readings(np.log([size, reach, noise]), t)
        slope = 1 / 36
        Y = B @ np.array([[8.0], [slope]]) + np.linalg.cholesky(
            A
        ) @ rng.standard_normal((n, DRAWS))
        found = both(Y, B, t)
        _, C = gls(Y, B, A)
        beta = np.stack([gls(y, B, A)[0][1] for y in Y.T])
        plain, left = np.linalg.lstsq(B, Y, rcond=None)[:2]
        spread = np.sqrt(left / (n - 2) * np.linalg.inv(B.T @ B)[1, 1])
        inside = lambda b, sd: float((np.abs(b - slope) < 1.96 * sd).mean())
        row = dict(
            days=n,
            known=inside(beta, C[1, 1] ** 0.5),
            plain=inside(plain[1], spread),
            true_sd=float(C[1, 1] ** 0.5),
            plain_sd=float(np.median(spread)),
        )
        for way, (b, sd, z, r) in found.items():
            row[way] = dict(
                inside=inside(b, sd),
                sd=float(np.median(sd)),
                size=float(np.median(z)),
                reach=float(np.median(r)),
            )
        out["rows"].append(row)
        print(row, flush=True)
    # the same model with the heat in K cm: only the restricted likelihood changes
    B, t, y = columns(d, s), d["t"], d["y"][s]
    A = readings(np.log([size, reach, noise]), t)
    volume = lambda B: 0.5 * np.linalg.slogdet(B.T @ np.linalg.solve(A, B))[1]
    out["units"] = float(volume(B * np.array([1, 100.0])) - volume(B))
    (HERE / "fits/settings.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["units"], as_depth(1 / 36, out["rows"][-1]["true_sd"]))
