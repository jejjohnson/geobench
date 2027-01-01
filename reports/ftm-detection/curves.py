"""A chance of detection as a curve: its shapes, its likelihood from hits and misses,
its best fit and draws of its posterior. Every page of chapter 25 fits with this."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr, ndtr, xlogy

from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
HALF = float(-np.log(np.log(2)))


def _complement(x):
    return -np.expm1(-np.exp(np.minimum(x - HALF, 30.0)))


def _log_complement(x):
    return np.log(np.maximum(_complement(x), np.finfo(float).tiny))


# a shape: its chance, and the logs of the chance and of its opposite. All are ½ at 0.
SHAPES = {
    "logistic": (expit, lambda x: -np.logaddexp(0, -x), lambda x: -np.logaddexp(0, x)),
    "probit": (ndtr, log_ndtr, lambda x: log_ndtr(-x)),
    "cloglog": (
        _complement,
        _log_complement,
        lambda x: -np.exp(np.minimum(x - HALF, 30.0)),
    ),
}


def in_usual_wind(rate, wind):
    """The log of the rate that would be as strong in the usual wind."""
    return np.log(np.asarray(rate) * CONFIG["wind"] / np.asarray(wind))


class Curve:
    """Hits and misses at known sizes, and the curve through them,

        p = shape(s (x − h − Σ c_j z_j)),

    where x is the log of the size, h the log of the size seen half of the time, s the
    slope, and z the conditions, which move the half-point. The unknowns are
    (h, log s, c_1, …), each with a normal prior (mean, standard deviation). A `ceiling`
    below 1 times p allows for a miss now and then, however strong the leak."""

    def __init__(self, x, seen, z=None, *, shape="logistic", priors=(), ceiling=1.0):
        self.x, self.seen = np.asarray(x, float), np.asarray(seen, bool)
        self.z = np.zeros((len(self.x), 0)) if z is None else np.asarray(z, float)
        self.shape, self.ceiling = shape, ceiling
        start = (CONFIG["half"], CONFIG["slope"])
        self.prior = np.array([*start, *priors], float)
        if len(self.prior) != 2 + self.z.shape[1]:
            raise ValueError("a prior for each condition, please")

    def inner(self, q, x=None, z=None):
        """What goes into the shape, (draws, points), for unknowns (draws, D)."""
        x = self.x if x is None else np.asarray(x, float)
        z = self.z if z is None else np.asarray(z, float)
        q = np.atleast_2d(q)
        return np.exp(q[:, 1:2]) * (x - q[:, :1] - q[:, 2:] @ z.T)

    def chance(self, q, x, z=None):
        z = np.zeros((len(x), 0)) if z is None else z
        return self.ceiling * SHAPES[self.shape][0](self.inner(q, x, z))

    def pointwise(self, q):
        """The log-likelihood of each pass, (draws, points)."""
        _, yes, no = SHAPES[self.shape]
        u = self.inner(q)
        if self.ceiling == 1:
            return np.where(self.seen, yes(u), no(u))
        top = np.log(self.ceiling)
        return np.where(self.seen, top + yes(u), np.log(-np.expm1(top + yes(u))))

    def log_prior(self, q):
        q = np.atleast_2d(q)
        return -0.5 * (((q - self.prior[:, 0]) / self.prior[:, 1]) ** 2).sum(1)

    def log_density(self, q):
        return self.pointwise(q).sum(1) + self.log_prior(q)

    def peak(self, prior=True):
        """The best unknowns, with or without the prior."""
        f = self.log_density if prior else lambda q: self.pointwise(q).sum(1)
        start = self.prior[:, 0].copy()
        start[0] = np.median(self.x)
        rough = minimize(lambda q: -f(q)[0], start, method="Nelder-Mead", options=ROUGH)
        return minimize(lambda q: -f(q)[0], rough.x, method="BFGS").x

    def draws(self, rng, **more):
        """Draws of the posterior, (kept, D), and what they are worth."""
        peak = self.peak()
        return weighted_draws(
            self.log_density,
            peak,
            np.linalg.inv(hessian(lambda q: -self.log_density(q)[0], peak)),
            rng,
            **{**CONFIG["draws"], **more},
        )


ROUGH = dict(maxiter=4000, maxfev=4000, xatol=1e-5, fatol=1e-7)


def hessian(f, q, step=1e-3):
    """Second derivatives by differences."""
    size = len(q)
    e = np.eye(size) * step
    out = np.zeros((size, size))
    for i in range(size):
        for j in range(i, size):
            out[i, j] = out[j, i] = (
                f(q + e[i] + e[j])
                - f(q + e[i] - e[j])
                - f(q - e[i] + e[j])
                + f(q - e[i] - e[j])
            ) / (4 * step**2)
    return out


def band(values, axis=0):
    """The middle and the 90 % band of draws."""
    low, middle, high = np.quantile(values, CONFIG["band"], axis=axis)
    return dict(half=middle, low=low, high=high)


def share(k, n):
    """The 90 % band of a share after k of n, with a flat prior for it."""
    from scipy.stats import beta

    low, high = beta.ppf([CONFIG["band"][0], CONFIG["band"][2]], k + 1, n - k + 1)
    return [float(low if k else 0.0), float(high if k < n else 1.0)]


def log_score(p, seen):
    """The log-score of each forecast chance: 0 is perfect."""
    p = np.clip(p, CONFIG["floor"], 1 - CONFIG["floor"])
    return xlogy(seen, p) + xlogy(1 - np.asarray(seen, float), 1 - p)
