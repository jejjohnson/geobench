"""The plane's side of chapter 29: where it looked and how often, the plumes it kept, and
the chance that it sees a leak."""

import json

import numpy as np
import shapely
from scipy.special import expit, ndtr
from wide import CONFIG as WIDE, DEGREE, HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SOUTH, NORTH, WEST, EAST = WIDE["regions"]["new_mexico"]
STEP = CONFIG["step"]
LATS = np.arange(SOUTH + STEP / 2, NORTH, STEP)
LONS = np.arange(WEST + STEP / 2, EAST, STEP)
GRID = np.meshgrid(LONS, LATS)
CELL = (DEGREE * STEP) ** 2 * np.cos(np.radians(GRID[1]))  # km2


def read_flights():
    return json.loads((HERE / "data/flights.json").read_text())


def looks_by_day(strips, plumes):
    """How often the strips of each day covered each cell of the grid and each plume's
    place, and the day of each plume. A plume's own strip always covers it, also where
    the plume lies on the strip's edge."""
    days = np.unique([s["time"][:10] for s in strips])
    on_grid = np.zeros((len(days), *GRID[0].shape))
    at = np.zeros((len(days), len(plumes["id"])))
    own = np.array([i.rsplit("-", 1)[0] for i in plumes["id"]])
    lon, lat = np.array(plumes["lon"]), np.array(plumes["lat"])
    for s in strips:
        shape = shapely.Polygon(s["true"] or s["drawn"]).buffer(0)
        k = np.searchsorted(days, s["time"][:10])
        on_grid[k] += shapely.contains_xy(shape, *GRID)
        at[k] += shapely.contains_xy(shape, lon, lat) | (own == s["name"])
    return days, on_grid, at, np.searchsorted(days, [t[:10] for t in plumes["time"]])


def spot(lat, lon):
    """The cell of the grid that a place is in: row, column and whether it is in the box."""
    row = np.floor((np.asarray(lat) - SOUTH) / STEP).astype(int)
    column = np.floor((np.asarray(lon) - WEST) / STEP).astype(int)
    there = (row >= 0) & (row < len(LATS)) & (column >= 0) & (column < len(LONS))
    return np.where(there, row, 0), np.where(there, column, 0), there


def numbers(values):
    """A column of the file as numbers, with a nan where there is none."""
    return np.array([np.nan if v is None else v for v in values], float)


def curves():
    """Draws of the chance curve of chapter 25, from pairs of looks minutes apart."""
    path = HERE.parent / "xev-permian-looks/fits/pairs.json"
    lines = np.array(json.loads(path.read_text())["some_lines"])
    return dict(zip(CONFIG["line"], lines.T, strict=True))


def chance(rate, wind, line):
    """The chance that one look sees a leak of a rate (kg/h) in a wind (m/s)."""
    need = line["half"] + line["power"] * np.log(wind / CONFIG["wind"])
    return expit(line["ceiling"]) * ndtr((np.log(rate) - need) / np.exp(line["blur"]))


def middle_line():
    return {k: np.median(v) for k, v in curves().items()}


def filled(plumes):
    """Rates and winds of a list of plumes: one without a rate gets the mean of the
    others, one without a wind the middle wind."""
    rate, wind = numbers(plumes["rate"]), numbers(plumes["wind"])
    known = np.isfinite(rate)
    rate = np.where(known, rate, np.nanmean(rate))
    return rate, np.where(np.isfinite(wind), wind, np.nanmedian(wind)), known
