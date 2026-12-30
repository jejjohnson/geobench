"""The year 2016 alone, 4,772 readings, where the dense solve is still possible: the numbers behind Steps 2 to 5.

    pixi run dvc repro reports/gp-preconditioned-cg/dvc.yaml:explain

For each size of the preparation: the residual and the error of a map after each step, and the condition number.
Then the log-determinant from 64 probes, not prepared and prepared twice, against the exact one.
"""

import json
from datetime import date

import numpy as np
from model import (
    HERE,
    SEED,
    Settings,
    around,
    kernel,
    places,
    prepare,
    ready_with,
    ships,
    solve,
    trend,
)
from scipy.linalg import cho_solve, cholesky, eigh, eigh_tridiagonal, eigvalsh

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


RANKS, SHOWN, MOST = CONFIG["ranks"], CONFIG["shown"], CONFIG["most"]
PROBES, LANCZOS = CONFIG["probes"], CONFIG["lanczos"]
NOON = (date(*CONFIG["day"]) - date(2015, 1, 1)).days + 0.5


def lanczos(product, z, steps):
    """log-determinants `zᵀ log(M) z` for the columns of `z`, with two rounds of orthogonalisation."""
    N = len(z)
    basis, diagonal, beside = [z / np.sqrt(N)], [], []
    for _ in range(steps):
        u = product(basis[-1])
        diagonal.append((u * basis[-1]).sum(0))
        for _ in range(2):
            for q in basis:
                u -= q * (q * u).sum(0)
        beside.append(np.linalg.norm(u, axis=0))
        basis.append(u / beside[-1])
    out = []
    for a, b in zip(np.array(diagonal).T, np.array(beside).T, strict=True):
        w, V = eigh_tridiagonal(a, b[:-1])
        out.append(N * V[0] ** 2 @ np.log(w))
    return np.array(out)


def log_determinants(A, ready, z):
    """One estimate per probe: `log|P| + zᵀ log(P^(−½) A P^(−½)) z`."""
    if not ready.factor.shape[1]:
        return lanczos(lambda q: A @ q, z, LANCZOS)
    w, V = eigh(ready.factor.T @ ready.factor)
    U, noise = ready.factor @ V / np.sqrt(w), ready.noise
    shrink = (1 / np.sqrt(w + noise**2) - 1 / noise)[:, None]
    root = lambda q: q / noise + U @ (shrink * (U.T @ q))
    return ready.logdet() + lanczos(lambda q: root(A @ root(q)), z, LANCZOS)


if __name__ == "__main__":
    s = Settings(
        **json.loads((HERE / "fits/settings.json").read_text())["both"]["settings"]
    )
    sea = ships()
    line = trend(sea)
    one = sea.pick(sea.year == 2016)
    y, where, N = around(one, line), one.where, len(one.co2)
    K = kernel(where, where, s)
    A = K + s.noise**2 * np.eye(N)
    root = cholesky(A, lower=True)
    exact, logdet = cho_solve((root, True), y), 2 * np.log(np.diag(root)).sum()
    lam = np.maximum(eigvalsh(K), 0)
    lon, lat = (
        part.ravel()
        for part in np.meshgrid(np.arange(-69, 0, 1.5), np.arange(36, 65, 1.0))
    )
    cross = kernel(places(lon, lat, np.full(len(lon), NOON)), where, s)
    true = cross @ exact
    full = prepare(where, s, RANKS[-1])
    residual, wrong, kappa = (
        np.full((len(RANKS), SHOWN), np.nan),
        np.full((len(RANKS), SHOWN), np.nan),
        [],
    )
    largest, steps = {}, {}
    for k, rank in enumerate(RANKS):
        ready = ready_with(full.factor, full.pivots, s, rank)
        maps = [np.sqrt((true**2).mean())]
        worst = [np.abs(true).max()]

        def watch(v, _):
            off = true - cross @ v[:, 0]
            maps.append(np.sqrt((off**2).mean()))
            worst.append(np.abs(off).max())

        _, left = solve(lambda q: A @ q, ready, y, 1e-8, MOST, watch)
        n = min(SHOWN, len(left))
        residual[k, :n], wrong[k, :n] = left[:n, 0], maps[:n]
        steps[rank] = int(np.argmax(left[:, 0] <= 0.01))
        largest[rank] = worst[steps[rank]]
        # P^(−½) A P^(−½) and the generalised problem A u = λ P u have the same eigenvalues
        P = ready.factor @ ready.factor.T + s.noise**2 * np.eye(N)
        ends = eigvalsh(A, P) if rank else lam + s.noise**2
        kappa.append(ends[-1] / ends[0])
        print(rank, round(kappa[-1], 1), steps[rank], flush=True)
    z = np.random.default_rng(SEED).choice([-1.0, 1.0], (N, PROBES))
    probes = {
        rank: log_determinants(A, ready_with(full.factor, full.pivots, s, rank), z)
        for rank in (0, 400, 1600)
    }
    np.savez_compressed(
        HERE / "fits/explain.npz",
        ranks=RANKS,
        kappa=kappa,
        residual=residual,
        wrong=wrong,
        pivots=full.pivots,
        probes=np.stack(list(probes.values())),
        logdet=logdet,
    )
    said = dict(
        readings=N, cruises=len(set(one.cruise)), fit_term=y @ exact, logdet=logdet, score=-0.5 * (y @ exact + logdet + N * np.log(2 * np.pi)),
        kappa_bound=N * (1 + s.variance / s.noise**2), effective_dimension=(lam / (lam + s.noise**2)).sum(),
        map_bound_at_1_percent=np.sqrt(s.variance) / s.noise * 0.01 * np.linalg.norm(y),
        kappa=dict(zip(RANKS, kappa, strict=True)), steps_to_1_percent=steps, map_error_at_1_percent={r: wrong[k, steps[r]] for k, r in enumerate(RANKS)}, largest_map_error=largest,
        probes={r: dict(mean=p.mean() - logdet, sd=p.std()) for r, p in probes.items()},
    )  # fmt: skip
    (HERE / "fits/explain.json").write_text(
        json.dumps(said, indent=1, default=float) + "\n"
    )
    print(json.dumps(said, indent=1, default=float))
