"""Max-stable storms: made-up yearly maxima of a Brown–Resnick process at many stations, exact, by the extremal functions of Dombry, Engelke and Oesting (2016)."""

import numpy as np


def variogram(h, reach, power):
    """γ(h) = (h / λ)^κ, the variance of the difference of the Gaussian field between two places."""
    return (h / reach) ** power


def brown_resnick(gamma, years, rng):
    """Maxima on the unit Fréchet scale for a matrix of γ between the stations: (year, station).

    Station by station, storms that are largest relative to it arrive in order of size. A storm counts if it does not pass what the stations before already have.
    """
    s = len(gamma)
    # W, a Gaussian field with this variogram that is 0 at the first station
    cov = 0.5 * (gamma[:, :1] + gamma[:1] - gamma)[1:, 1:]
    size, turn = np.linalg.eigh(cov)
    root = turn * np.sqrt(np.maximum(size, 0))
    z = np.zeros((years, s))
    for j in range(s):
        time = rng.exponential(size=years)
        busy = np.flatnonzero(1 / time > z[:, j])
        while busy.size:
            w = np.zeros((busy.size, s))
            w[:, 1:] = rng.standard_normal((busy.size, s - 1)) @ root.T
            # the storm at station j has height 1 / time, and E[Y] = 1 elsewhere
            storm = np.exp(w - w[:, j : j + 1] - 0.5 * gamma[j]) / time[busy, None]
            new = (storm[:, :j] < z[busy, :j]).all(1)
            z[busy[new]] = np.maximum(z[busy[new]], storm[new])
            time[busy] += rng.exponential(size=busy.size)
            busy = busy[1 / time[busy] > z[busy, j]]
    return z


def uniform(z):
    """The unit Fréchet scale to the uniform one, exp(-1/z)."""
    return np.exp(-1 / z)
