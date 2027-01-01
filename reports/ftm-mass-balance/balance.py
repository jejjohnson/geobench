"""What the five pages of chapter 19 share: real ground with simulated plumes on it, a
mask, the three lengths that go with a mass, and the flux through lines."""

import json
from pathlib import Path

import numpy as np
from plumax.geo.plume_array import plume_length, plume_mask, wind_advection_cone
from rasterio import Affine
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.optimize import least_squares

from geobench.tutorials.groups import touching_groups
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
MADE = read_settings(HERE / "make_plumes.py")
SOURCE = tuple(MADE["source"])  # the pixel of the leak in a simulated picture
LEARN = np.arange(MADE["count"]) % 2 == 0  # half of the plumes fit, the rest test


class Ground:
    """The desert of chapter 12 as the filter reads it, in ppm m."""

    def __init__(self):
        with np.load(HERE / "fits/desert.npz") as f:
            self.reading, self.clean = f["reading"].astype(float), f["clean"]
            self.outline = f["outline"]
            self.size, self.unit = float(f["size"]), float(f["unit"])
            self.gas, self.reads = f["gas"], f["reads"]
        self.kg = self.unit * self.size**2  # kg in a pixel that holds 1 ppm m
        self.noise = float(self.reading[self.clean].std())
        # where a plume was, clean pixels of the same detector column stand in
        rng = np.random.default_rng(CONFIG["seed"])
        self.empty = self.reading.copy()
        for column, good in zip(self.empty.T, self.clean.T, strict=True):
            column[~good] = rng.choice(column[good], (~good).sum())
        self.soft = {0: self.noise} | {
            b: float(gaussian_filter(self.empty, b)[self.clean].std())
            for b in CONFIG["blurs"]
        }

    def mass(self, mask):
        """The kg that the map holds in a mask."""
        return float(self.reading[mask].sum() * self.kg)

    def read(self, gas):
        """What the filter reads of some gas, ppm m. It knows where the plume is, so it
        learns nothing from it (the two passes of 13.4)."""
        return np.interp(gas, self.gas, self.reads)

    def piece(self, rng, shape):
        """The reading of a clean piece of the desert, turned over at random."""
        while True:
            r, c = (
                rng.integers(0, n - m + 1)
                for n, m in zip(self.clean.shape, shape, strict=True)
            )
            box = slice(r, r + shape[0]), slice(c, c + shape[1])
            if self.clean[box].mean() > CONFIG["mostly_clean"]:
                return self.empty[box][:: rng.choice([-1, 1])]


class Plumes:
    """The simulated plumes, as ppm m of 1 kg/h. `wind`, `depth` and `strength` are the
    world of each. `shown` are those that the figures use."""

    def __init__(self, unit):
        with np.load(HERE / "fits/plumes.npz") as f:
            gas, worlds = f["gas"] / (1000 * unit), f["worlds"]
        count = MADE["count"]
        self.gas = gas[:count]
        self.wind, self.depth, self.strength = worlds[:count].T
        self.shown, at = {}, count
        for name, one in MADE["shown"].items():
            self.shown[name] = gas[at : at + one["count"]]
            at += one["count"]


def draw_mask(reading, ground, line=None, blur=None, grow=0, near=SOURCE, least=None):
    """The plume of a source: pixels whose blurred reading is above `line` noises of the
    blurred ground, and that touch each other and the surroundings of the source."""
    line = CONFIG["line"] if line is None else line
    blur = CONFIG["blur"] if blur is None else blur
    least = CONFIG["least"] if least is None else least
    soft = gaussian_filter(reading, blur) if blur else reading
    mask = plume_mask(soft, threshold=line * ground.soft[blur], min_area_px=least)
    if near is not None:
        mask = beside(mask, near)
    if grow:
        mask = binary_dilation(mask, np.ones((3, 3)), iterations=grow)
    return mask


def beside(mask, source):
    """The pieces of a mask that come near a pixel."""
    names, _ = touching_groups(mask)
    reach = CONFIG["near"]
    box = tuple(slice(max(s - reach, 0), s + reach + 1) for s in source)
    own = np.setdiff1d(names[box], [0])
    return np.isin(names, own)


def own_outline(ground, p):
    """The published outline that a leak lies in, without those of its neighbours."""
    names, _ = touching_groups(ground.outline)
    r, c = p["row"], p["column"]
    n = CONFIG["near"]
    near = names[max(r - n, 0) : r + n + 1, max(c - n, 0) : c + n + 1]
    return names == np.bincount(near[near > 0]).argmax()


def published_mask(ground, p):
    """The pixels that count for a published leak: its outline, up to its length."""
    way = distance(ground.clean.shape, (p["row"], p["column"]), ground.size)[0]
    return own_outline(ground, p) & (way <= p["fetch"])


def cone(shape, size, half):
    """The pixels downwind of the source, up to `half` degrees to each side."""
    return wind_advection_cone(
        shape,
        Affine(size, 0, 0, 0, -size, 0),
        source=((SOURCE[1] + 0.5) * size, -(SOURCE[0] + 0.5) * size),
        wind_u=1.0,
        wind_v=0.0,
        half_angle_deg=half,
        max_distance=size * sum(shape),
    )


def distance(shape, source, size):
    """How far each pixel is from the source: in a straight line, and downwind [m]."""
    rows, columns = np.indices(shape)
    along = (columns - source[1]) * size
    return np.hypot((rows - source[0]) * size, along), along


def mass_and_length(reading, mask, ground, source=SOURCE):
    """kg in the mask and the lengths that can go with it [m], by name: the side of a
    square of the same area; the longest way across; and the circle around the source
    that holds the mask, or the largest one allowed, with the mass inside it."""
    if not mask.any():
        return {}
    size, way = ground.size, distance(mask.shape, source, ground.size)[0]
    mass = float(reading[mask].sum() * ground.kg)
    step = Affine(size, 0, 0, 0, -size, 0)
    far = float(min(way[mask].max() + size / 2, CONFIG["circle"]))
    inside = mask & (way <= far)
    return dict(
        square=(mass, float(np.sqrt(mask.sum()) * size)),
        longest=(mass, plume_length(mask, step) + size),
        circle=(float(reading[inside].sum() * ground.kg), far),
    )


def through_lines(reading, mask, ground):
    """kg per m of way downwind, in each column of a picture whose wind blows along
    the rows: the integral along a line across the plume."""
    return np.where(mask, reading, 0).sum(0) * ground.kg / ground.size


def save(name, values):
    """Write `fits/<name>.json`."""
    file = HERE / f"fits/{name}.json"
    file.write_text(json.dumps(values, indent=1, allow_nan=False))


def calibrate(wind, effective, form="linear"):
    """a and b of U_eff = a U10 + b, or of a ln(U10) + b: the smallest squares of
    ln(U_eff) less ln(what the line says)."""
    x = np.log(wind) if form == "log" else wind
    start = np.polyfit(x, effective, 1)
    miss = lambda k: np.log(np.maximum(k[0] * x + k[1], 1e-3) / effective)
    return least_squares(miss, start).x


def line(k, wind, form="linear"):
    """The wind that goes with a length, for a wind at 10 m [m/s]."""
    return k[0] * (np.log(wind) if form == "log" else wind) + k[1]


def spread(ratios):
    """The middle of some ratios, where 8 of 10 lie, and the standard deviation of
    their logarithm."""
    low, middle, high = np.quantile(ratios, [0.1, 0.5, 0.9])
    return dict(
        half=float(middle),
        likely=[float(low), float(high)],
        log=float(np.std(np.log(ratios))),
    )


def leaks():
    """The leak of each simulated plume, kg/h: as likely in each octave."""
    rng = np.random.default_rng(CONFIG["seed"])
    return np.exp(rng.uniform(*np.log(CONFIG["leaks"]), MADE["count"]))


def readings(plumes, ground, rates):
    """Each simulated plume with its leak, on a clean piece of the desert."""
    rng = np.random.default_rng([CONFIG["seed"], 1])
    for gas, rate in zip(plumes.gas, rates, strict=True):
        yield rate * gas, ground.read(rate * gas) + ground.piece(rng, gas.shape)


def winds_that_fit(plumes, ground, rates, **rule):
    """For each plume and each length, the wind that makes Q = U M / L true [m/s], and
    the numbers behind it, by the name of the length."""
    out = {n: np.full((len(rates), 3), np.nan) for n in ("square", "longest", "circle")}
    for i, (_, reading) in enumerate(readings(plumes, ground, rates)):
        mask = draw_mask(reading, ground, **rule)
        for n, (mass, long) in mass_and_length(reading, mask, ground).items():
            out[n][i] = rates[i] / 3600 * long / mass, mass, long
    return out
