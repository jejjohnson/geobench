"""What the three kinds of satellite make of one made field: maps in small squares from one
look and from many. The pages of chapter 30 share them."""

import numpy as np
from field import (
    CONFIG as FIELD,
    chance,
    on_squares,
    opinion,
    solve,
    winds,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def found(field, speed, rng):
    """One look of the point imager: which leaks it finds, and the rate it reads (t/h)."""
    p = FIELD["point"]
    ok = rng.uniform(size=len(field["rate"])) < chance(field["rate"], speed)
    off = np.log(p["misread"])
    return ok, field["rate"] * np.exp(rng.normal(-(off**2) / 2, off, len(ok)))


def point_map(field, looks, rng):
    """The leaks found in some looks, averaged over the looks, in small squares."""
    (speed, _), _ = winds(rng, looks)
    seen = [(s, *found(field, s, rng)) for s in speed]
    return [on_squares(field["at"][ok], read[ok]) for _, ok, read in seen], seen


def readings(eye, field, sites, looks, rng, told=True):
    """The normal equations of some looks of a satellite with pixels at one field, and the
    picture of the first look (gas and reading, ppb). With `told` the map is fitted with
    the wind that a weather model says, which isn't quite the wind that blew."""
    blew, says = winds(rng, looks)
    says = says if told else blew
    normal, pull, first = 0.0, 0.0, None
    for one, other in zip(
        zip(*blew, strict=True), zip(*says, strict=True), strict=True
    ):
        gas, seen = eye.look(field, sites, *one, rng)
        on = eye.slope(*other)
        normal = normal + on.T @ eye.keep @ on
        pull = pull + on.T @ eye.keep @ seen
        if first is None:
            first = gas, seen, one
    return normal, pull, first


def guess():
    """What the fits believe first: the same everywhere."""
    o = CONFIG["opinion"]
    return opinion(o["mean"], o["apart"], o["shared"])


def map_of(normal, pull, start=None):
    return solve(normal, pull, *(guess() if start is None else start))
