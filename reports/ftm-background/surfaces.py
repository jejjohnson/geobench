"""A background by simulation: a mixture of measured surfaces under the light model of chapter 9, fitted to the bands that methane leaves alone."""

import numpy as np
from ground import near, patterns
from light import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def library(nm, kinds=("city", "ground", "plants")):
    """ln of the measured reflectances at the bands, (spectra, bands)."""
    f = np.load(HERE / "data/surfaces.npz")
    chosen = np.isin(f["kind"], kinds)
    spectra = f["spectra"][chosen]
    spectra = spectra[(spectra > CONFIG["black"]).all(1)]
    return np.log(np.stack([np.interp(nm, f["nm"], s) for s in spectra]))


class Simulator:
    """ln light = ln(Sun, slant and air) + mean surface + patterns 𝐳, with one number for the water."""

    def __init__(self, ground, kinds=("city", "ground", "plants")):
        self.light = ground.light
        self.bands = self.light.known
        self.know = np.any([near(ground.nm, *part) for part in CONFIG["known"]], 0)[self.bands]
        self.feels = ground.feels[self.bands]
        self.nm = ground.nm[self.bands]
        self.sun = np.log(self.light.sun[self.bands] * 1e3 * self.light.slant / np.pi)  # mW m-2 nm-1 sr-1
        self.mean, self.p, self.size = patterns(library(self.nm, kinds), CONFIG["patterns"])

    def air(self, water):
        return self.light.through(water, 0.0)[..., self.bands]

    def __call__(self, z, water):
        """ln light of the known bands for codes (..., patterns) and water (...)."""
        return self.sun + self.air(water) + self.mean + z @ self.p.T

    def fit(self, ln, noise, trust=CONFIG["trust"]):
        """The surface codes and the water of pixels, from the free bands alone. `ln` and `noise` (pixels, all bands)."""
        y, k, w = ln[:, self.bands][:, self.know], self.know, CONFIG["water"]
        error = np.median(noise[:, self.bands][:, k], 0) ** 2 + trust**2
        water = np.full(len(y), w["start"])
        for _ in range(3):  # the light bends with the water: look again from the last answer
            step = w["step"]
            slope = ((self.air(water.mean() + step) - self.air(water.mean() - step)) / 2 / step)[k]
            a = np.column_stack([self.p[k], slope])
            before = np.append(1 / self.size, 1 / w["spread"] ** 2)
            left = y - (self.sun + self.air(water) + self.mean)[:, k] + water[:, None] * slope
            right = (left / error) @ a + before * np.append(np.zeros(len(self.size)), w["start"])
            state = np.linalg.solve(a.T @ (a / error[:, None]) + np.diag(before), right.T).T
            water = np.clip(state[:, -1], *w["range"])
        return state[:, :-1], water
