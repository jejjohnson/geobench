"""Checks of the short formulas, against gaussx, dense algebra and one solve for each reading.

PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters --locked python check.py
"""

import gaussx_infer as gi
import jax.numpy as jnp
import lineax as lx
import numpy as np
from chain import steps
from clock import Gains, wave
from ice import readings
from model import NAMES, covariance, evidence, left_out, log_density, predict


t, y = readings(36.0, 40.0)
y = y - y.mean()
for kind in NAMES:
    s = np.log([1.8, 0.5, 0.7, 1.0, 0.05][: len(NAMES[kind])])
    A = covariance(kind, s, jnp.asarray(t))
    op = lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag)
    # one reading at a time: gaussx's leave-one-out, and a solve without the reading
    off, var = left_out(A, jnp.asarray(y))
    theirs = gi.leave_one_out_cv(op, jnp.asarray(y))
    assert (
        abs(theirs.loo_means - (y - off)).max() < 1e-8
        and abs(theirs.loo_variances - var).max() < 1e-8
    )
    assert abs(theirs.loo_log_likelihood - log_density(off, var).sum()) < 1e-7
    for length in (1, 10):
        off, var = left_out(A, jnp.asarray(y), length)
        i = np.arange(30, 30 + length)
        rest = np.delete(np.arange(len(t)), i)
        mean, wide = predict(kind, s, t[rest], y[rest], t[i])
        assert (
            abs(off[i] - (y[i] - mean)).max() < 1e-8 and abs(var[i] - wide).max() < 1e-8
        )
    # the evidence is the sum of the steps, in any order
    for o in (np.arange(len(t)), np.random.default_rng(0).permutation(len(t))):
        assert (
            abs(steps(np.asarray(A)[np.ix_(o, o)], y[o]).sum() - evidence(A, y)) < 1e-7
        )
    # a wave as two more columns
    H = wave(t, 1.47)
    B = np.asarray(A) + 3.0**2 * H @ H.T
    more, one = Gains(np.asarray(A), y[:, None])(H, 3.0)
    assert abs(more[0] - (evidence(jnp.asarray(B), y) - evidence(A, y))) < 1e-7
    assert (
        abs(
            one[0]
            - (
                log_density(*left_out(jnp.asarray(B), jnp.asarray(y)))
                - log_density(*left_out(A, jnp.asarray(y)))
            ).sum()
        )
        < 1e-7
    )
print("all good")
