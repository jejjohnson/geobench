"""What the pages of chapter 11 share: the pictures, the light that a plume takes from bands 11 and 12, and a leak of our own."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from air import GASES, Bands, opacity, slab, standard
from fit_slab_or_layers import air_mass, kilograms, ppm_m
from fit_sun_to_sensor import depths
from plumax.gauss_plume import power_law_width, rotate_to_wind_frame, unit_column
from radtrax.atmosphere import ATM_TO_PA
from radtrax.retrieval.band_table import BandTable

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
BANDS = tuple(read_settings(HERE / "fetch_passes.py")["bands"])
AIR = standard(GASES["long"])
UNIT = ppm_m(AIR)  # kg m-2 in one ppm m, at the ground
HOUR = 3600.0


def passes(place):
    """The pictures of a place, (days, bands, rows, columns), and what is known about each day."""
    days = json.loads((HERE / f"data/{place}.json").read_text())
    light = np.load(HERE / f"data/{place}.npz")["bands"].astype(float)
    for d in days:
        d["path"] = air_mass(d["sun"], d["view"])
    return light, days


def tables():
    """For each satellite the darkness that a plume adds to band 12 alone (`one`) and to band 12 over band 11 (`two`),
    against the plume in ppm m and the air mass: radtrax's tables, to be read in both directions."""
    ax = CONFIG["plumes"]
    plumes = np.concatenate([[0.0], np.geomspace(ax["least"], ax["most"], ax["count"])])
    paths = np.linspace(*CONFIG["paths"])
    near = slab(
        AIR, float(AIR.p_pa[0] / ATM_TO_PA), float(AIR.t_k[0])
    )  # the air that the plume is in
    dark = {}
    for window, band in (("long", "B12"), ("short", "B11")):
        (lines, square), dry = depths(window)
        methane = opacity(window, ["CH4"])
        k = np.asarray(methane(near)).sum(0) / kilograms(near).sum()  # m2 kg-1
        b = Bands(methane.nu_cm, [dict(srf=[c, band]) for c in CONFIG["crafts"]])
        light = np.array(
            [
                [b(np.exp(-a * (lines + square + dry + k * x * UNIT))) for x in plumes]
                for a in paths
            ]
        )
        dark[band] = -np.log(light / light[:, :1])  # (paths, plumes, satellites)
    return {
        craft: dict(
            one=BandTable(paths, plumes, dark["B12"][..., i]),
            two=BandTable(paths, plumes, dark["B12"][..., i] - dark["B11"][..., i]),
        )
        for i, craft in enumerate(CONFIG["crafts"])
    }


def leak(shape, rate, wind, toward, source):
    """The column of a steady leak, ppm m, on a grid that is finer than the pixels. `toward` is where the wind
    blows, in degrees anticlockwise from the right of the picture; `source` is a row and a column of pixels."""
    fine, step = CONFIG["leak"]["fine"], CONFIG["pixel"]
    y, x = (
        (np.arange(n * fine) + 0.5) / fine - s
        for n, s in zip(shape, source, strict=True)
    )
    x, y = np.meshgrid(x * step, -y * step)
    turn = np.deg2rad(toward)
    along, across = rotate_to_wind_frame(
        jnp.array(x), jnp.array(y), 0.0, 0.0, np.cos(turn), np.sin(turn)
    )
    width = power_law_width(along, **CONFIG["leak"]["width"])
    column = unit_column(along, across, width, pixel_size=step / fine)
    return np.asarray(rate / HOUR / wind * column) / UNIT


def pixels(fine):
    """The mean over the points of each pixel."""
    n = CONFIG["leak"]["fine"]
    return fine.reshape(fine.shape[0] // n, n, fine.shape[1] // n, n).mean((1, 3))


def plant(b11, b12, gas, table, path):
    """The two bands with a leak over them. A pixel sees the mean light under its gas, not the light under its mean gas."""
    twelve = np.asarray(table["one"](gas, path))
    eleven = twelve - np.asarray(table["two"](gas, path))
    return b11 * pixels(np.exp(-eleven)), b12 * pixels(np.exp(-twelve))


def spread(x, keep=None):
    """How far the pixels scatter: half of the range that holds the middle 68 %. A few bright pixels don't move it."""
    low, high = np.quantile(x if keep is None else x[keep], [0.16, 0.84])
    return float((high - low) / 2)


def number(day):
    """A day as a count of days."""
    return int(np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}").astype(int))


def save(name, values):
    """Write `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{name}.json").write_text(
        json.dumps(values, indent=1, allow_nan=False)
    )
