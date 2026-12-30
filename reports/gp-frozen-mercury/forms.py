"""What a gap costs in each form of the same GP: a long record of daily weather, with every day and with a tenth of them missing.

pixi run dvc repro reports/gp-frozen-mercury/dvc.yaml:forms
"""

import json

import numpy as np
from model import HERE
from scipy.linalg import cho_factor, cho_solve, solveh_banded, toeplitz
from scipy.sparse.linalg import LinearOperator, cg

from geobench.tutorials.kernels import matern
from geobench.tutorials.runs import median_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
N, NOISE, RATE = CONFIG["days"], CONFIG["noise"] ** 2, np.sqrt(3) / CONFIG["length"]
STEP = np.exp(-RATE) * np.array(
    [[1 + RATE, 1.0], [-(RATE**2), 1 - RATE]]
)  # the state (f, f′) from day to day
FIRST = CONFIG["size"] ** 2 * np.diag([1.0, RATE**2])
JUMP = FIRST - STEP @ FIRST @ STEP.T


def covariance(days):
    return CONFIG["size"] ** 2 * matern(days, CONFIG["length"])


def moment(y, seen):
    """K_oo + σ²I, a Cholesky factor of it, and the mean on every day."""
    K = toeplitz(covariance(np.arange(N)))
    row = np.flatnonzero(seen)
    return K[:, row] @ cho_solve(
        cho_factor(K[np.ix_(row, row)] + NOISE * np.eye(len(row)), lower=True), y[row]
    )


def precision(y, seen):
    """The banded precision of all states, plus 1/σ² on the days with a reading."""
    back = np.linalg.inv(JUMP)
    main = np.repeat((back + STEP.T @ back @ STEP)[None], N, 0)
    main[0] = np.linalg.inv(FIRST) + STEP.T @ back @ STEP
    main[-1] = back
    main[:, 0, 0] += seen / NOISE
    side = -back @ STEP  # block (n + 1, n)
    band = np.zeros((4, 2 * N))  # the lower diagonals
    band[0, 0::2], band[0, 1::2], band[1, 0::2] = (
        main[:, 0, 0],
        main[:, 1, 1],
        main[:, 1, 0],
    )
    band[1, 1:-1:2], band[2, 0:-2:2], band[2, 1:-2:2], band[3, 0:-2:2] = (
        side[0, 1],
        side[0, 0],
        side[1, 1],
        side[1, 0],
    )
    right = np.zeros(2 * N)
    right[0::2] = np.where(seen, y, 0) / NOISE
    return solveh_banded(band, right, lower=True)[0::2]


ITERATIONS = {}


def spectral(y, seen):
    """A record that closes to a ring: one FFT solve, or conjugate gradients when days are missing."""
    far = np.minimum(np.arange(N), N - np.arange(N))
    power = np.fft.rfft(covariance(far)).real
    times = lambda x, p: np.fft.irfft(np.fft.rfft(x) * p, N)
    if seen.all():
        return times(y, power / (power + NOISE))
    count = []
    row = np.flatnonzero(seen)

    def product(x):
        full = np.zeros(N)
        full[row] = x
        return times(full, power)[row] + NOISE * x

    x, failed = cg(
        LinearOperator((len(row),) * 2, product),
        y[row],
        rtol=CONFIG["tolerance"],
        maxiter=CONFIG["iterations"],
        callback=count.append,
    )
    assert not failed
    ITERATIONS["spectral"] = len(count)
    full = np.zeros(N)
    full[row] = x
    return times(full, power)


def filter_and_smoother(y, seen):
    """Kalman's filter, that skips the update of a day without a reading, and the smoother back."""
    m, P = np.zeros((N, 2)), np.zeros((N, 2, 2))
    a, A = np.zeros((N, 2)), np.zeros((N, 2, 2))
    now, C = np.zeros(2), FIRST
    for n in range(N):
        if n:
            now, C = STEP @ now, STEP @ C @ STEP.T + JUMP
        a[n], A[n] = now, C
        if seen[n]:
            gain = C[:, 0] / (C[0, 0] + NOISE)
            now, C = now + gain * (y[n] - now[0]), C - np.outer(gain, C[0])
        m[n], P[n] = now, C
    for n in range(N - 2, -1, -1):
        back = P[n] @ STEP.T @ np.linalg.inv(A[n + 1])
        m[n] += back @ (m[n + 1] - a[n + 1])
    return m[:, 0]


FORMS = dict(
    moment=moment, precision=precision, spectral=spectral, state=filter_and_smoother
)

if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    every = np.ones(N, bool)
    some = rng.random(N) >= CONFIG["gaps"]
    y = np.linalg.cholesky(toeplitz(covariance(np.arange(N)))) @ rng.standard_normal(
        N
    ) + np.sqrt(NOISE) * rng.standard_normal(N)
    inner = slice(
        CONFIG["ends"], -CONFIG["ends"]
    )  # the ring of the spectral form differs at the ends
    said = {}
    for name, solve in FORMS.items():
        seconds = [
            median_seconds(
                lambda seen=seen, solve=solve: solve(y, seen),
                fewest=CONFIG["repeats"],
                at_least=CONFIG["seconds"],
            )
            for seen in (every, some)
        ]
        off = [
            float(abs(solve(y, seen) - moment(y, seen))[inner].max())
            for seen in (every, some)
        ]
        said[name] = dict(every=seconds[0], some=seconds[1], off=max(off))
        print(name, said[name])
    said["iterations"], said["seen"] = ITERATIONS["spectral"], int(some.sum())
    print(said["iterations"], said["seen"])
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/forms.json").write_text(json.dumps(said, indent=1))
