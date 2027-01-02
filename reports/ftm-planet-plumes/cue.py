"""What a wide eye saw near each look of a sharp one: TROPOMI's plumes of 2021 around the
looks of Tanager-1 and EMIT."""

import numpy as np
from orbits import HERE
from scipy.spatial import cKDTree

from geobench.tutorials.globe import on_globe
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
RADIUS = 6371.0  # km


def table():
    """The published plumes of 2021."""
    return np.genfromtxt(
        HERE / "data/published.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding=None,
    )


def near(latitude, longitude, km):
    """How many of TROPOMI's plumes lie within `km` of each place, and how far the
    nearest one is."""
    wide = table()
    tree = cKDTree(on_globe(wide["lat"], wide["lon"], RADIUS))
    place = on_globe(latitude, longitude, RADIUS)
    return tree.query_ball_point(place, km, return_length=True), tree.query(place)[0]


def looks():
    """The clear looks of the sharp satellites in the order of time: which satellite, the
    middle of the picture, the methane it found in t/h, and TROPOMI's plumes near it."""
    d = np.load(HERE / "data/sharp.npz")
    rate = d["rate"].astype(float)
    for name in np.unique(d["instrument"]):
        own = d["instrument"] == name
        # a plume without a rate is not zero: it gets the middle rate of its satellite
        rate[own & np.isnan(rate)] = np.nanmedian(rate[own])
    in_look = d["look"] >= 0
    size = len(d["look_of"])
    found = np.bincount(d["look"][in_look], rate[in_look], size)
    plumes = np.bincount(d["look"][in_look], minlength=size)
    west, south, east, north = d["look_bounds"].astype(float).T
    use = np.flatnonzero(d["look_clear"])
    use = use[np.argsort(d["look_time"][use], kind="stable")]
    latitude, longitude = ((south + north) / 2)[use], ((west + east) / 2)[use]
    many, far = near(latitude, longitude, CONFIG["near"])
    return dict(
        of=d["look_of"][use],
        latitude=latitude,
        longitude=longitude,
        found=found[use],
        plumes=plumes[use],
        near=many,
        far=far,
    )


def kind(many):
    """The class of a place by TROPOMI's plumes near it: 0 for none, and up."""
    return np.digitize(many, CONFIG["classes"])


def targets(d):
    """Places with several looks, squares of a quarter of a degree: the methane of every
    look at each, in the order of time, and what TROPOMI saw near it."""
    size = CONFIG["square"]
    square = [np.round(d[k] / size) for k in ("latitude", "longitude")]
    _, of = np.unique(np.stack(square, 1), axis=0, return_inverse=True)
    of = of.ravel()
    parts = np.split(np.argsort(of, kind="stable"), np.cumsum(np.bincount(of))[:-1])
    parts = [p for p in parts if len(p) >= CONFIG["least"]]
    mean = lambda k: np.array([d[k][p].mean() for p in parts])
    return dict(
        looks=[d["found"][p] for p in parts],
        near=np.array([d["near"][p].max() for p in parts]),
        latitude=mean("latitude"),
        longitude=mean("longitude"),
    )
