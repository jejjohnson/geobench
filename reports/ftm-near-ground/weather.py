"""The year of weather that the three pages read, and the law of the wind near the
ground."""

import json
from pathlib import Path

import numpy as np
from geophysix.surface_layer import momentum_correction, surface_layer_scales
from geophysix.thermo import dry_air_density

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
PLACES = read_settings(HERE / "fetch_weather.py")["places"]
TOP, LOW = CONFIG["top"], CONFIG["low"]
MINUTE = np.timedelta64(1, "m")


def read(name):
    with np.load(HERE / f"data/{name}.npz") as file:
        return dict(file)


def save(name, values):
    (HERE / "fits").mkdir(exist_ok=True)
    text = json.dumps(values, default=lambda v: v.tolist(), allow_nan=False)
    (HERE / f"fits/{name}.json").write_text(text + "\n")


_models = {}


def model(name, place):
    """Every hour of a model at a place, by the name of what it holds."""
    if name not in _models:
        _models[name] = read(name)
    held = _models[name]
    k = list(held["places"]).index(place)
    return {
        n: v[..., k].astype(float)
        for n, v in held.items()
        if n not in ("places", "hours")
    }


def hours():
    if "era5" not in _models:
        _models["era5"] = read("era5")
    return _models["era5"]["hours"]


def reports(place):
    """The reports of an airport, and for each hour the number of the nearest one, or -1."""
    held, when = read(f"airport_{place}"), hours().astype("datetime64[m]")
    right = np.clip(np.searchsorted(held["when"], when), 1, len(held["when"]) - 1)
    late = held["when"][right] - when
    early = when - held["when"][right - 1]
    nearest = np.where(early <= late, right - 1, right)
    off = np.minimum(np.abs(early), np.abs(late))
    return held, np.where(off <= CONFIG["near"] * MINUTE, nearest, -1)


def airport(place):
    """An airport's wind, direction and clouds at each hour, NaN where it has none."""
    held, which = reports(place)
    pick = lambda v: np.where(which >= 0, v[which].astype(float), np.nan)
    return {n: pick(held[n]) for n in ("wind", "turn", "cloudy")}


def mast(place, when):
    """The five minutes of a mast that `when` lies in, and the sun of the hour before."""
    held = read(f"mast_{place}")
    # a mean carries the time at which it ends
    k = np.minimum(np.searchsorted(held["when"], when), len(held["when"]) - 1)
    wait = held["when"][k] - when
    good = (wait >= 0 * MINUTE) & (wait < CONFIG["mast"]["step"] * MINUTE)
    many = CONFIG["mast"]["sun"]
    sun = np.convolve(held["sun"], np.ones(many) / many)[: len(held["sun"])]
    return {
        n: np.where(good, v[k].astype(float), np.nan)
        for n, v in dict(wind=held["wind"], sun=sun).items()
    }


def clock(where):
    """The hour of each time by the Sun."""
    return (hours().astype("datetime64[h]").astype(int) + CONFIG["clocks"][where]) % 24


def days(where):
    """The day of each time by the Sun, which starts at midnight."""
    return (hours().astype(int) + CONFIG["clocks"][where]) // 24


def scales(wind, flux, temperature, pressure, roughness, height=TOP):
    """The friction velocity and the inverse Obukhov length. `flux` is upwards, W/m2."""
    return surface_layer_scales(
        wind,
        height,
        roughness,
        flux,
        temperature,
        dry_air_density(pressure, temperature),
        stable_limit="cap",
        n_iterations=CONFIG["rounds"],
    )


def shape(height, inverse, roughness):
    """ln(z/z0) - psi(z/L) + psi(z0/L): the wind at a height, in units of u*/kappa."""
    return (
        np.log(height / roughness)
        - momentum_correction(height * inverse)
        + momentum_correction(roughness * inverse)
    )


def redraws(day, seed):
    """Redraws of whole days: for each, how often every hour counts."""
    names, where = np.unique(day, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(CONFIG["draws"]):
        yield np.bincount(
            rng.integers(len(names), size=len(names)), minlength=len(names)
        )[where]


def ranged(value, day, seed=CONFIG["seed"]):
    """A number `value(weights)`, and where 8 of 10 redraws of the days put it."""
    middle = float(value(np.ones(len(day))))
    drawn = [value(w) for w in redraws(day, seed)]
    return dict(half=middle, likely=np.quantile(drawn, CONFIG["range"]).tolist())
