"""A gauge and the cell above it: the yearly maxima of every gauge of Iberia, and what the reanalysis has at the same place in the same years."""

import numpy as np
from cube import YEARS, cube
from every import OWN, SHAPES, table, weights
from pyrox_xtreme.extraction import temporal_block_maxima
from rain import gauges
from network import stations


def at_points(maps, lat, lon):
    """A map between its points, along straight lines: (..., place)."""
    places = {k: ("place", np.asarray(v, float)) for k, v in (("latitude", lat), ("longitude", lon))}
    return maps.interp(places, kwargs=dict(fill_value=None)).values


def tops():
    """The wettest day of each year at every point of the box, mm: (year, latitude, longitude)."""
    return temporal_block_maxima(cube("morning").morning, "YS")


def gauge_years():
    """The 110 long gauges of chapter 12 and the 596 others: where they are, and the wettest day of each whole year, (gauge, year) in mm."""
    where, _, y = stations()
    new, more = gauges()
    return where, y, new, more


def numbers(maxima):
    """The three numbers of a GEV at every point of the box, on a map: the best location and scale for the mean of the shape."""
    y = maxima.values.reshape(len(YEARS), -1).T.astype(float)
    fits = table(y)
    w = weights(fits.evidence + OWN)
    two = np.einsum("ck,ckj->cj", w, fits.peak)
    return np.concatenate([two, (w @ SHAPES)[:, None]], 1).reshape(*maxima.shape[1:], 3)
