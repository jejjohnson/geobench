"""The scenes of chapter 14: which bands feel methane and which don't, which pixels can be trusted, plumes that are put in, and the gas that is read back."""

from dataclasses import dataclass
from functools import cache

import jax.numpy as jnp
import numpy as np
from light import HERE, Light
from plumax.gauss_plume import power_law_width, unit_column
from scene import read_scene
from scipy.ndimage import binary_dilation

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


@dataclass
class Ground:
    """A scene as ln of its light, (rows, columns, bands), and what the light model says about its bands."""

    name: str
    nm: np.ndarray
    ln: np.ndarray
    noise: np.ndarray  # of ln light
    light: Light
    feels: np.ndarray  # the bands where methane absorbs: 𝐲_in
    free: np.ndarray  # the bands where it doesn't: 𝐲_out
    good: np.ndarray  # pixels without clouds and without dark water
    fold: np.ndarray  # which of the hidden parts a pixel belongs to
    rgb: np.ndarray  # as the eye would see it, 0 … 1

    @property
    def x(self):
        """ln light in the free bands."""
        return self.ln[..., self.free]

    @property
    def y(self):
        """ln light in the bands that feel methane."""
        return self.ln[..., self.feels]

    @property
    def r(self):
        """The noise of `y`."""
        return self.noise[..., self.feels]

    def shadow(self, plume):
        """What a plume, ppm m, adds to `y`."""
        return self.light.shadow(plume)[..., self.feels]

    @property
    def target(self):
        """The slope of `y` for a faint plume, per ppm m."""
        return self.light.target()[self.feels]

    def hide(self, fit, x=None, y=None, seen=None):
        """Predict `y` for every pixel from the parts of the scene that it isn't in. `fit(x, y, x_new)`; `seen` can leave more pixels out of the learning."""
        x, y = self.x if x is None else x, self.y if y is None else y
        seen = self.good if seen is None else seen & self.good
        out = np.full((*self.good.shape, y.shape[-1]), np.nan)
        for k in range(CONFIG["folds"]):
            new = self.good & (self.fold == k)
            learn = seen & (self.fold != k)
            out[new] = fit(x[learn], y[learn], x[new])
        return out

    def even(self, guess, y=None, seen=None):
        """A guess without its stripes: every detector column has an error of its own in every band. It is the mean of what the guess misses in the column, over the parts of the scene that the pixel isn't in."""
        y = self.y if y is None else y
        seen = self.good if seen is None else seen & self.good
        out = np.array(guess)
        for k in range(CONFIG["folds"]):
            learn = seen & (self.fold != k)
            miss = np.where(learn[..., None], y - guess, 0.0)
            count = learn.sum(0)[:, None]
            whole = miss.sum((0, 1)) / count.sum()  # what a column with few pixels leans on
            own = (miss.sum(0) + CONFIG["lean"] * whole) / (count + CONFIG["lean"])
            out += np.where((self.fold == k)[..., None], own, 0.0)
        return out


def near(nm, low, high):
    return (nm > low) & (nm < high)


@cache
def load(name):
    """A scene, ready to use."""
    s, c = read_scene(name), CONFIG["scenes"][name]
    nm = s.wavelength.values
    y = s.radiance.transpose("row", "column", "band").values
    feels = near(nm, *CONFIG["feels"])
    free = np.any([near(nm, *part) for part in CONFIG["free"]], axis=0)
    at = lambda v: y[..., np.argmin(np.abs(nm - v))]
    blue = at(CONFIG["cloud"]["nm"])
    cloud = binary_dilation(blue > c["cloud"] * np.median(blue), iterations=CONFIG["cloud"]["grow"])
    middle = np.median(y[..., feels], axis=(0, 1))
    dark = (y[..., feels] < CONFIG["dark"] * middle).any(-1) | (y[..., free] <= 0).any(-1)
    good = ~cloud & ~dark
    if "leave" in c:  # rows and columns around gas that is known to be there
        top, bottom, left, right = c["leave"]
        good[top:bottom, left:right] = False
    eye = np.stack([at(v) for v in CONFIG["eye"]], -1)
    y = np.where(good[..., None], np.maximum(y, 1e-6), 1.0)
    noise = np.sqrt(s.noise_start.values + s.noise_slope.values * y) / y
    row, column = np.indices(good.shape)
    fold = (row // CONFIG["block"] * 7 + column // CONFIG["block"] * 3) % CONFIG["folds"]
    low, high = np.percentile(eye, CONFIG["eye_range"], axis=(0, 1))
    return Ground(name, nm, np.log(y), noise, Light.load(name), feels, free, good, fold, np.clip((eye - low) / (high - low), 0, 1) ** 0.7)


def plume(shape, source, towards, rate, wind):
    """The extra column of a steady leak, ppm m. `source` in rows and columns, `towards` in degrees clockwise from up."""
    row, column = np.indices(shape)
    side = CONFIG["pixel"]
    up, right = (source[0] - row) * side, (column - source[1]) * side
    a = np.deg2rad(towards)
    along, across = up * np.cos(a) + right * np.sin(a), right * np.cos(a) - up * np.sin(a)
    width = power_law_width(jnp.asarray(along), **CONFIG["spread"])
    column_mass = rate / 3600 / wind * unit_column(jnp.asarray(along), jnp.asarray(across), width, pixel_size=side)
    return np.nan_to_num(np.asarray(column_mass)) / unit()


@cache
def unit():
    """kg m-2 in 1 ppm m at the ground."""
    from air import standard
    from fit_slab_or_layers import ppm_m

    return ppm_m(standard())


def read_gas(ground, left, cov, rounds=3):
    """The gas in what is left over, ppm m, and its standard error: least squares that knows how the errors of the bands go together. `left` is ln light minus the background, (..., bands); `cov` one matrix, or one a pixel."""
    axis = np.linspace(*CONFIG["axis"])
    curve = ground.shadow(axis)  # (values, bands)
    slope = np.gradient(curve, axis, axis=0)
    look = lambda table, a: np.stack([np.interp(a, axis, c) for c in table.T], -1)
    gas = np.zeros(left.shape[:-1])
    inverse = np.linalg.inv(cov)
    for _ in range(rounds):  # Gauss and Newton: the light of a strong plume bends
        s = look(slope, gas)
        ws = np.einsum("...ij,...j->...i", inverse, s)
        worth = (s * ws).sum(-1)
        gas = gas + ((left - look(curve, gas)) * ws).sum(-1) / worth
    return gas, 1 / np.sqrt(worth)


def spread(values):
    """The standard deviation that a normal law would have with the same middle half: single wild pixels don't move it."""
    low, high = np.nanquantile(values, [0.25, 0.75])
    return float((high - low) / 1.349)


def by_sureness(gas, sure, by, groups=10):
    """Pixels in groups from sure to unsure, by the error bars `by`: what the error bars `sure` say in each, how much false gas there is, and how much of it lies in the 95 % range."""
    edges = np.quantile(by, np.linspace(0, 1, groups + 1))
    parts = [(by >= a) & (by <= b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return [[float(np.sqrt((sure[m] ** 2).mean())), float(gas[m].std()), float((np.abs(gas[m] / sure[m]) < 1.96).mean())] for m in parts]


def patterns(x, count):
    """The mean and the first patterns of rows, (bands,) and (bands, count)."""
    mean = x.mean(0)
    values, vectors = np.linalg.eigh((x - mean).T @ (x - mean) / len(x))
    return mean, vectors[:, ::-1][:, :count], values[::-1][:count]


def linear(count):
    """Predict with the first patterns of the free bands and a straight line."""

    def fit(x, y, new):
        mean, p, _ = patterns(x, count)
        z = (x - mean) @ p
        slope = np.linalg.lstsq(z, y - y.mean(0), rcond=None)[0]
        return (new - mean) @ p @ slope + y.mean(0)

    return fit


def footprint(gas, least, grow):
    """The pixels with more gas than `least`, and the same grown by some pixels, which the learning leaves out."""
    inside = gas > least
    return inside, binary_dilation(inside, iterations=grow)


def places(ground, count, seed, leak, least):
    """The same leak in many places and directions, on pixels that can be trusted: the gas of each, ppm m."""
    rng = np.random.default_rng(seed)
    rows, columns = ground.good.shape
    found = []
    while len(found) < count:
        source = (rng.uniform(0, rows), rng.uniform(0, columns))
        gas = plume((rows, columns), source, rng.uniform(0, 360), leak["rate"], leak["wind"])
        inside = gas > least
        edge = inside[[0, -1]].any() or inside[:, [0, -1]].any()
        if inside.any() and not edge and ground.good[inside].mean() > CONFIG["enough"]:
            found.append(gas)
    return found
