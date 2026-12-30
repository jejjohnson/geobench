"""Checks of the formulas: the forecasts against a plain solve, the scores against their definitions.

PYTHONPATH=../../src uv run --locked python check.py
"""

import kernellib as kl
import numpy as np
from diagnostix.skill import crps, crps_gaussian, pit_gaussian
from model import KINDS, NAMES, covariance, forecast, kernel
from nino import Record
from scipy.integrate import trapezoid
from scipy.stats import norm


record = Record()
s = np.log([0.8, 1.2, 3.5, 0.3, 5.0, 0.05])
assert NAMES == ("swing", "memory", "period", "slow", "slow_memory", "noise")
starts = record.starts(12)[[0, 5, 17, 100]]
for kind in KINDS:
    mean, C = forecast(kind, s, record, starts, 60, 12)
    for k, a in enumerate(starts):
        # the kernel of kernellib with a factor for each month, and a solve for this start alone
        t = (
            record.time[a - 59 : a + 13] - record.time[a]
        )  # near zero: kernellib squares the times before it subtracts them
        base = kernel(s)
        factor = (
            record.season[record.month[a - 59 : a + 13]]
            if kind == "season"
            else np.ones(72)
        )
        A = (
            np.asarray(base(t[:, None], t[:, None])) * np.outer(factor, factor)
            + 1.0
            + 0.05**2 * np.eye(72)
        )
        assert abs(A - np.asarray(covariance(kind, s, record, a - 59, 72))).max() < 1e-9
        G = np.linalg.solve(A[:60, :60], A[:60, 60:])
        assert (
            abs(mean[k] - record.y[a - 59 : a + 1] @ G).max() < 1e-8
            and abs(C[k] - (A[60:, 60:] - A[60:, :60] @ G)).max() < 1e-8
        )
    # nothing after the start is used
    later = record.y.copy()
    later[starts[0] + 1 :] = 99.0
    assert (
        abs(forecast(kind, s, record, starts[:1], 60, 12, later)[0] - mean[0]).max()
        == 0
    )
assert isinstance(base, kl.AbstractKernel)
# the CRPS is the area between the forecast's CDF and the step at the truth, squared
x = np.linspace(-20, 20, 400_001)
assert (
    abs(
        trapezoid((norm.cdf(x, 0.3, 0.7) - (x > 1.0)) ** 2, x)
        - float(crps_gaussian(0.3, 0.7, 1.0))
    )
    < 1e-4
)
draws = np.random.default_rng(0).normal(0.3, 0.7, 20_000)
assert abs(float(crps(draws, 1.0)) - float(crps_gaussian(0.3, 0.7, 1.0))) < 0.01
assert abs(float(pit_gaussian(0.3, 0.7, 1.0)) - norm.cdf(1.0)) < 1e-12
print("all good")
