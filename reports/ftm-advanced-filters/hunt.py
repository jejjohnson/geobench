"""What the eight pages of chapter 13 share: a scene with its clean ground, a matched
filter, and a way to judge a method that gives each the same number of false finds."""

import json
import sys
from pathlib import Path

import jax
import numpy as np
from scipy.stats import median_abs_deviation

from geobench.tutorials.groups import touching_groups
from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.gaussian_plume import gaussian_plume_column


HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ftm-matched-filter"))  # chapter 12: scenes, target

from ground import Desert  # noqa: E402
from scene import read_scene  # noqa: E402
from target import Fingerprint  # noqa: E402


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)


class Scene:
    """A scene of chapter 12 in methane's window.

    `ln` is the logarithm of the light (row, column, channel), `faint` methane's
    fingerprint per ppm m, `clean` says which pixels have no plume that we know of.
    """

    def __init__(self, name):
        if name == "desert":
            d = Desert()
            self.light, self.nm = d.light, d.nm
            data = read_scene(name, *CONFIG["window"])
            self.parts = data.noise_start.values, data.noise_slope.values
            self.clean, self.print, self.pixel = d.clean, d.print, d.pixel
            self.published = d.published
        else:
            data = read_scene(name, *CONFIG["window"])
            self.light, self.nm = data.radiance.values, data.wavelength.values
            self.parts = data.noise_start.values, data.noise_slope.values
            angles = [float(data[f"{of}_zenith"].median()) for of in ("sun", "sensor")]
            self.print = Fingerprint(self.nm, data.width.values, *angles)
            self.clean = np.ones(self.light.shape[:2], bool)
            top, bottom, west, east = CONFIG["left_out"][name]
            self.clean[top:bottom, west:east] = False
            self.pixel = side_lengths(data.latitude.values, data.longitude.values)
        self.ln = np.log(np.maximum(self.light, CONFIG["darkest"]))
        self.shape, self.bands = self.ln.shape[:2], self.ln.shape[2]
        self.faint, self.unit = self.print.faint(), self.print.unit
        self.size = float(np.sqrt(self.pixel[0] * self.pixel[1]))  # m
        self.square = float(self.clean.sum() * self.size**2 / 1e6)  # km2
        self.gas = np.geomspace(*CONFIG["gas"][:2], CONFIG["gas"][2])
        self.kept = np.log(self.print.kept(self.gas))  # ln of what is left of the light

    def noise_at(self, light):
        """The instrument's noise in each channel at so much light."""
        return np.sqrt(self.parts[0] + self.parts[1] * light)

    def darker(self, gas, kept=None):
        """What a map of gas, ppm m, adds to ln(light): by `kept`, a column for each
        channel and a row for each of `self.gas`, if the channels aren't the scene's."""
        kept = self.kept if kept is None else kept
        out = np.zeros((*gas.shape, kept.shape[1]))
        some = gas > 0
        for band in range(kept.shape[1]):
            out[some, band] = np.interp(
                gas[some], np.r_[0, self.gas], np.r_[0, kept[:, band]]
            )
        return out


def side_lengths(latitude, longitude):
    """The sides of a pixel in m, along the flight and across."""
    turn = np.cos(np.deg2rad(latitude.mean()))
    return tuple(
        float(
            np.median(
                np.hypot(
                    np.diff(latitude, axis=axis), np.diff(longitude, axis=axis) * turn
                )
            )
            * 111195
        )
        for axis in (0, 1)
    )


def even(values, clean):
    """A cube less the mean of the clean pixels of each detector column, a zero for
    each. What is left has a mean of about zero."""
    some = np.where(clean[..., None], values, np.nan)
    return values - np.nanmean(some, axis=0)


def weigh(covariance, target):
    """The matched filter's weights, so that `weights @ target` is 1, and the noise
    that it expects: `radtrax.retrieval.matched_filter.apply_image` and `score_std` in
    NumPy, which a run of some thousand small filters needs."""
    w = np.linalg.solve(covariance, target)
    energy = float(w @ target)
    return w / energy, energy**-0.5


def one_ground(values, clean, target):
    """The plain filter of chapter 12: readings in the units of the target, and the
    noise it expects."""
    pixels = values[clean]
    weights, noise = weigh(np.cov(pixels.T), target)
    return (values - pixels.mean(0)) @ weights, noise


def on_light(ln, scene):
    """The same on the light in place of its logarithm: the light, its clean mean, the
    weights and the noise."""
    light = np.exp(even(ln, scene.clean))
    pixels = light[scene.clean]
    mean = pixels.mean(0)
    return light, mean, *weigh(np.cov(pixels.T), scene.faint * mean)


def robust(values):
    """The spread of the middle of some numbers, as a bell curve's."""
    return float(median_abs_deviation(values, scale="normal"))


def finds(map_, line, clean=True, least=CONFIG["touch"]):
    """Where a map has groups of enough touching pixels above a line, and how many."""
    names, count = touching_groups((map_ > line) & clean, least)
    return names > 0, count


def line_for(map_, clean, false):
    """The line that leaves at most so many false finds in clean ground, and so does
    every line above it. It comes down in steps of 0.2 %, because finds that join on a
    low line count as one: the number of finds goes up and down."""
    high, step = float(map_[clean].max()), 1.002
    while high > 0.01 and finds(map_, high / step, clean)[1] <= false:
        high /= step
    low = high / step
    for _ in range(20):  # the edge inside the last step
        middle = (low + high) / 2
        if finds(map_, middle, clean)[1] > false:
            low = middle
        else:
            high = middle
    return high


class Leaks:
    """Plumes of leaks in clean places of a scene, in four directions of the wind."""

    def __init__(self, scene, seed, count=None):
        rule, rng = CONFIG["leaks"], np.random.default_rng(seed)
        one = plume(scene, rule["wind"], *rule["reach"])
        self.gas = np.zeros(scene.shape)  # ppm m of 1 kg/h
        self.names = np.zeros(scene.shape, int)
        taken, self.count, tries = ~scene.clean, 0, 0
        while self.count < (count or rule["each"]) and tries < 50000:
            tries += 1
            here = np.rot90(one, rng.integers(4))
            r, c = (
                rng.integers(0, n - m)
                for n, m in zip(scene.shape, here.shape, strict=True)
            )
            box = slice(r, r + here.shape[0]), slice(c, c + here.shape[1])
            if taken[box].any():
                continue
            self.count += 1
            taken[box] = True
            self.gas[box] = here
            self.names[box] = np.where(here > rule["own"] * here.max(), self.count, 0)


def plume(scene, wind, along, across):
    """ppm m that 1 kg/h makes, rows across the wind and columns along it."""
    x = (np.arange(along) + 0.5) * scene.size
    y = (np.arange(across) - across // 2) * scene.size
    return gaussian_plume_column(1 / 3600, wind, x, y, scene.size).T / scene.unit


RATES = np.geomspace(*CONFIG["leaks"]["rates"][:2], CONFIG["leaks"]["rates"][2])


def crossing(rates, share):
    """The leak that is found half of the time, between the rates that were tried."""
    share = np.maximum.accumulate(share)
    if share[-1] < 0.5:
        return float("nan")
    i = int(np.argmax(share >= 0.5))
    if i == 0:
        return float(rates[0])
    part = (0.5 - share[i - 1]) / (share[i] - share[i - 1])
    return float(rates[i - 1] * (rates[i] / rates[i - 1]) ** part)


class Judge:
    """Puts leaks into a scene and asks a method for them."""

    def __init__(self, scene, layouts=CONFIG["leaks"]["layouts"]):
        self.scene = scene
        seeds = np.random.SeedSequence(CONFIG["leaks"]["seed"]).spawn(layouts)
        self.leaks = [Leaks(scene, s) for s in seeds]

    def __call__(self, method, falses=(CONFIG["wrong"],)):
        """`method` turns ln(light) into a map in noises. It learns its
        filters from the scene with the leaks in it, so that they can spoil them."""
        scene, clean = self.scene, self.scene.clean
        before = method(scene.ln)
        lines = {f: line_for(before, clean, f) for f in falses}
        old = {f: finds(before, z, clean)[0] for f, z in lines.items()}
        seen = {f: [] for f in falses}
        for one in self.leaks:
            hits = {f: np.zeros((one.count, len(RATES)), bool) for f in falses}
            for k, rate in enumerate(RATES):
                after = method(scene.ln + scene.darker(rate * one.gas))
                for f, z in lines.items():
                    new = finds(after, z, clean)[0] & ~old[f]
                    found = np.setdiff1d(one.names[new], [0])
                    hits[f][found - 1, k] = True
            for f in falses:
                seen[f].append(hits[f])
        out = {}
        for f in falses:
            hits = np.concatenate(seen[f])
            rng = np.random.default_rng(CONFIG["leaks"]["seed"])
            tries = [
                crossing(RATES, hits[rng.integers(0, len(hits), len(hits))].mean(0))
                for _ in range(CONFIG["tries"])
            ]
            tries = np.nan_to_num(tries, nan=RATES[-1])
            half = crossing(RATES, hits.mean(0))
            out[f] = dict(
                half=half if np.isfinite(half) else None,
                likely=np.quantile(tries, [0.1, 0.9]).tolist(),
                line=lines[f],
                share=hits.mean(0).tolist(),
            )
        return out if len(falses) > 1 else out[falses[0]]


def piece(map_, show):
    """The piece of a map that a figure shows."""
    return map_[slice(*show["rows"]), slice(*show["columns"])]


def save(name, values):
    """Write `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    file = HERE / f"fits/{name}.json"
    file.write_text(json.dumps(values, indent=1, allow_nan=False))
