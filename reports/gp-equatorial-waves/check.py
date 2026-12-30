"""Compare `model.py` with the dense covariance on a small grid. Prints the largest differences.

pixi run python reports/gp-equatorial-waves/check.py
"""

import numpy as np
from model import NOISE, START, Ahead, grid, read, spectra, whole_score


SEED = 0


def dense(table, days, boxes):
    """The covariance between readings at some days and boxes, from the variance of every wave."""
    kernel = np.fft.ifft2(table)
    assert np.abs(kernel.imag).max() < 1e-10 * kernel.real.max()
    n_t, n_l = table.shape
    return lambda a, b: kernel.real[
        (a[0][:, None] - b[0]) % n_t, (a[1][:, None] - b[1]) % n_l
    ]


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    for n_t, n_l in ((24, 10), (21, 9)):
        Y, (m, w) = 10 * rng.normal(size=(n_t, n_l)), grid(n_t, n_l)
        at, y = np.divmod(np.arange(Y.size), n_l), Y.ravel()
        parts = spectra(START, m, w)
        A = dense(sum(parts.values()) + START[NOISE] ** 2, n_t, n_l)(at, at)
        means, bars, trade = read(START, Y)
        score = -0.5 * (
            y @ np.linalg.solve(A, y)
            + np.linalg.slogdet(A)[1]
            + y.size * np.log(2 * np.pi)
        )
        out = dict(score=abs(whole_score(START, Y) - score), mean=0.0, bar=0.0)
        for name, table in parts.items():
            C = dense(table, n_t, n_l)(at, at)
            out["mean"] = max(
                out["mean"],
                np.abs(C @ np.linalg.solve(A, y) - means[name].ravel()).max(),
            )
            out["bar"] = max(
                out["bar"],
                np.abs(np.diag(C - C @ np.linalg.solve(A, C)) - bars[name] ** 2).max(),
            )
        print((n_t, n_l), {k: f"{v:.1e}" for k, v in out.items()})
        assert max(out.values()) < 1e-8
    long, past, ahead, n_l = 64, 12, 5, 10
    names, Y = ("mjo", "red"), rng.normal(size=(past, n_l))
    parts = spectra(START, *grid(long, n_l))
    old, new = (
        np.divmod(np.arange(past * n_l), n_l),
        np.divmod(np.arange(ahead * n_l) + past * n_l, n_l),
    )
    A = dense(sum(parts.values()) + START[NOISE] ** 2, long, n_l)(old, old)
    wanted = dense(sum(parts[name] for name in names), long, n_l)
    C, model = wanted(new, old), Ahead(START, past, ahead, names, n_l, long)
    left = np.diag(wanted(new, new) - C @ np.linalg.solve(A, C.T)).reshape(ahead, n_l)
    out = dict(
        ahead=np.abs(model(Y).ravel() - C @ np.linalg.solve(A, Y.ravel())).max(),
        sd=np.abs(left - model.sd[:, None] ** 2).max(),
    )
    print({k: f"{v:.1e}" for k, v in out.items()})
    assert max(out.values()) < 1e-8
