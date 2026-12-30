"""Every pass over the patch hidden once: the exact GP, four sizes of the full table, and the nearest reading.

The exact error of a hidden pass needs no new fit: with `P = A⁻¹`, it is `P_kk⁻¹ (P y)_k`, with the covariance `P_kk⁻¹`.
"""

import json

import numpy as np
from model import HERE, SMALL_PASS, Summary, fitted_settings, inverse, kernel, read_week
from patch import STEPS, cut, looks
from scipy.linalg import cholesky, lapack, solve_triangular
from whole import nearest, score, total


if __name__ == "__main__":
    s, week = fitted_settings(), read_week()
    x, y = cut(week, week.vapour.mean())
    orbit = cut(week._replace(vapour=week.orbit.astype(float)), 0.0)[1].astype(int)
    order = [k for k in np.unique(orbit) if (orbit == k).sum() >= SMALL_PASS]
    out = dict(passes=len(order))
    A = kernel(x, x, s)
    A[np.diag_indices_from(A)] += s.noise**2
    L = cholesky(A, lower=True, overwrite_a=True, check_finite=False)
    P, _ = lapack.dpotri(L, lower=1, overwrite_c=1)
    P = np.tril(P) + np.tril(P, -1).T
    white, rows = P @ y, []
    for k in order:
        mine = np.flatnonzero(orbit == k)
        C = inverse(cholesky(P[np.ix_(mine, mine)], lower=True))
        rows.append(score(C @ white[mine], np.diag(C)))
    out["exact"] = total(rows)
    del A, L, P
    for step in STEPS[1:]:
        for kind, look in looks(step).items():
            q, rows = Summary(look, s), []
            U = q.at(x)
            G, b = U.T @ U, U.T @ y
            for k in order:
                V, there = U[orbit == k], y[orbit == k]
                m, L = q.best(G - V.T @ V, b - V.T @ there)
                rows.append(
                    score(
                        there - V @ m,
                        s.size**2
                        - (V**2).sum(1)
                        + (solve_triangular(L, V.T, lower=True) ** 2).sum(0)
                        + s.noise**2,
                    )
                )
            out[f"{kind}_{len(look)}"] = total(rows)
    out["nearest"] = total([nearest(x, y, orbit == k) for k in order])
    (HERE / "fits/passes.json").write_text(json.dumps(out, indent=1))
    print(
        out["passes"],
        {
            k: (round(v["rmse"], 3), round(v["inside"], 3))
            for k, v in out.items()
            if k != "passes"
        },
    )
