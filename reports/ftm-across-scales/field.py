"""The box that chapter 30 stays with, in New Mexico's part of the Permian: its real sites,
made fields of leaks on them, and what three kinds of satellite would see of such a field."""

import sys
from functools import cache
from pathlib import Path

import numpy as np
from scipy.special import expit

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
TOTAL = HERE.parent / "ftm-basin-total"
sys.path.insert(0, str(TOTAL))  # the plane, TROPOMI and the winds of chapter 29

from wide import CONFIG as WIDE, DEGREE, read_wind  # noqa: E402


SOUTH, NORTH, WEST, EAST = CONFIG["box"]
SMALL, LARGE = CONFIG["small"], CONFIG["large"]
ROWS, COLUMNS = round((NORTH - SOUTH) / SMALL), round((EAST - WEST) / SMALL)
ALONG = DEGREE * np.cos(np.radians((SOUTH + NORTH) / 2))  # km in a degree of longitude
SIZE = np.array([(EAST - WEST) * ALONG, (NORTH - SOUTH) * DEGREE])  # km
HEAVY = WIDE["ppb"] * CONFIG["air"]  # kg/m2 of methane in one ppb of the column here


def km(lat, lon):
    """Places as km east and north of the box's south-west corner."""
    return np.stack(
        [(np.asarray(lon) - WEST) * ALONG, (np.asarray(lat) - SOUTH) * DEGREE], -1
    )


def square(at, step=SMALL):
    """The number of the square (row from the south, then column) that holds each place,
    -1 outside the box."""
    side = np.array([step * ALONG, step * DEGREE])
    k = np.floor(at / side + 1e-9).astype(int)
    rows, columns = round((NORTH - SOUTH) / step), round((EAST - WEST) / step)
    there = (k >= 0).all(-1) & (k[..., 0] < columns) & (k[..., 1] < rows)
    return np.where(there, k[..., 1] * columns + k[..., 0], -1)


def on_squares(at, rate, step=SMALL):
    """The sum of what lies in each square. Nothing is lost inside the box."""
    k = square(at, step)
    many = round((NORTH - SOUTH) / step) * round((EAST - WEST) / step)
    return np.bincount(k[k >= 0], np.broadcast_to(rate, k.shape)[k >= 0], many)


def up(values, by=round(LARGE / SMALL)):
    """Small squares added up into blocks of `by` times `by`."""
    v = np.asarray(values).reshape(*np.shape(values)[:-1], ROWS, COLUMNS)
    v = v[..., : ROWS // by * by, : COLUMNS // by * by]
    shape = (*v.shape[:-2], ROWS // by, by, COLUMNS // by, by)
    return v.reshape(shape).sum((-3, -1)).reshape(*v.shape[:-2], -1)


def centres(step=SMALL):
    """The middle of each square, km."""
    x = (np.arange(round((EAST - WEST) / step)) + 0.5) * step * ALONG
    y = (np.arange(round((NORTH - SOUTH) / step)) + 0.5) * step * DEGREE
    return np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)


def read_sites():
    """The sites of wells in the box: where they are and the share of its gas they make."""
    with np.load(TOTAL / "data/ground.npz") as held:
        at = km(held["site_lat"], held["site_lon"])
        gas = held["site_gas"]
    m = square(at) >= 0
    return at[m], gas[m] / gas[m].sum()


def leaky(gas):
    """How likely each site is to hold a large leak, as shares: a power of its gas, as the
    plane's finds say (tutorial 30.3)."""
    weight = (gas + CONFIG["made"]["floor"] * gas.mean()) ** CONFIG["made"]["power"]
    return weight / weight.sum()


def make_field(at, gas, rng):
    """One made moment: large leaks at some sites, and a little gas from every site. Gives
    where and how large the leaks are (t/h), and the small gas of each site (t/h)."""
    c = CONFIG["made"]
    lumps = np.exp(rng.normal(0, c["lumps"], ROWS * COLUMNS))[square(at)]
    weight = leaky(gas) * lumps
    many = rng.poisson(c["leaks"] * np.exp(rng.normal(0, c["busy"])))
    k = rng.choice(len(at), many, p=weight / weight.sum())
    rate = np.exp(rng.normal(np.log(c["middle"]), c["spread"], many)) / 1e3
    small = np.exp(rng.normal(0, c["site_spread"], len(at)))
    small *= c["site"] / 1e3 / np.exp(c["site_spread"] ** 2 / 2)
    small *= np.exp(rng.normal(0, c["drips"]))
    return dict(at=at[k], rate=rate, site=k, small=small)


def whole(field, sites):
    """The total of each small square, t/h."""
    return on_squares(field["at"], field["rate"]) + on_squares(sites, field["small"])


def chance(rate, speed, half=None):
    """The chance that the point imager sees a leak (t/h) in a wind (m/s)."""
    p = CONFIG["point"]
    half = (p["half"] if half is None else half) * (speed / p["wind"]) ** p["power"]
    return p["best"] * expit(p["slope"] * np.log(np.maximum(rate, 1e-9) * 1e3 / half))


def width(hours, gust=None, memory=None, first=0.0):
    """How wide a puff is (km, one sigma) after some hours of gusts (m/s) that remember for
    a while (hours): chapter 29's, or others. `first` is how wide it was born."""
    g = WIDE["footprint"]
    gust, keep = gust or g["gust"], memory or g["memory"]
    t = np.maximum(hours, 0)
    late = np.maximum(t - keep * (1 - np.exp(-t / keep)), 0)
    return np.hypot(first, gust * 3.6 * np.sqrt(2 * keep * late))


def columns_over(places, at, speed, toward, size=0.0):
    """What one t/h at each of `at` (km) adds to the column at each of `places`, in ppb,
    for a steady wind (m/s) that blows `toward` (radians from east). `size` (km) is how wide the source
    or the eye is."""
    d = places[:, None] - at[None]
    x = d[..., 0] * np.cos(toward) + d[..., 1] * np.sin(toward)
    y = -d[..., 0] * np.sin(toward) + d[..., 1] * np.cos(toward)
    s = np.hypot(width(x / speed / 3.6), size)
    # a source of some size begins to show before its middle
    begun = expit(x / max(size, 1e-3) * 1.7)
    line = 1e3 / 3600 / speed  # kg of methane on each metre of the way
    return (
        begun
        * np.exp(-0.5 * (y / s) ** 2)
        / (np.sqrt(2 * np.pi) * s * 1e3)
        * line
        / HEAVY
    )


class Eye:
    """A satellite that sees gas in pixels: its pixels' middles, and the spread of its
    errors, which neighbours share over some km. The level and the slopes of the
    background are unknown in each look."""

    def __init__(self, pixel, noise, alike):
        x, y = (np.arange(pixel / 2, s, pixel) for s in SIZE)
        self.pixel, self.shape = pixel, (len(y), len(x))
        self.at = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
        far = np.linalg.norm(self.at[:, None] - self.at[None], axis=-1)
        error = noise**2 * np.exp(-far / alike)
        self.draw = np.linalg.cholesky(error + 1e-9 * noise**2 * np.eye(len(far)))
        base = np.c_[np.ones(len(self.at)), self.at / SIZE]
        keep = np.linalg.inv(error)
        on = keep @ base
        # readings are judged without the part that any background could explain
        self.keep = keep - on @ np.linalg.solve(base.T @ on, on.T)

    def slope(self, speed, toward, at=None, size=None):
        """What one t/h from each small square adds to each pixel, ppb."""
        fine = SMALL * DEGREE / np.sqrt(12)
        at, size = (centres(), fine) if at is None else (at, size or 0.0)
        return columns_over(
            self.at, at, speed, toward, np.hypot(size, self.pixel / np.sqrt(12))
        )

    def look(self, field, sites, speed, toward, rng):
        """One made picture of a field, ppb over the background."""
        gas = self.slope(speed, toward, field["at"]) @ field["rate"]
        gas += self.slope(speed, toward) @ on_squares(sites, field["small"])
        return gas, gas + self.draw @ rng.standard_normal(len(gas))


def opinion(mean, apart, shared):
    """What is believed before any look: each small square holds `mean` t/h, off by a share
    `apart` of its own, and all of them are off together by a share `shared`."""
    n = ROWS * COLUMNS
    mean = np.broadcast_to(mean, n)
    return mean, np.diag((apart * mean) ** 2) + shared**2 * np.outer(mean, mean)


def solve(normal, pull, mean, cov):
    """A map from readings (their normal equations) and an opinion: middle and covariance."""
    solid = np.linalg.inv(np.linalg.inv(cov) + normal)
    return mean + solid @ (pull - normal @ mean), solid


def eyes():
    return {k: Eye(**CONFIG[k]) for k in ("area", "globe")}


@cache
def afternoons():
    """The wind of the mixed layer over the box on each early afternoon of 2024, m/s."""
    w = CONFIG["winds"]
    wind, lat, lon = read_wind()
    i = np.abs(lat - (SOUTH + NORTH) / 2).argmin()
    j = np.abs(lon - (WEST + EAST) / 2).argmin()
    wind = wind[w["hour"] :: 24, i, j]
    return wind[np.abs(wind) > w["least"]]


def winds(rng, many):
    """Winds of real early afternoons of 2024 over the box: what blows, and what the
    weather model says. Speed (m/s) and where the wind goes (radians from east)."""
    w = CONFIG["winds"]
    wind = rng.choice(afternoons(), many)
    off = rng.normal(0, w["scatter"], (2, many))
    told = wind + off[0] + 1j * off[1]
    told *= np.maximum(np.abs(told), w["least"]) / np.abs(told)
    return (np.abs(wind), np.angle(wind)), (np.abs(told), np.angle(told))
