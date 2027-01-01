"""Many finds of the same places, and how they become one list: a row for each site."""

from functools import cache
from pathlib import Path

import numpy as np
from fields import CONFIG as FIELDS, FETCH
from pyproj import Transformer
from read_dates import CONFIG as DATES

from geobench.kb.backends.numpy.clustering import density_clustering
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
METRE = FIELDS["unit"]


def scenes_of(year):
    """The pictures of a year; `2026+` has the five more."""
    three = DATES["scenes"][year.removesuffix("+")]
    return sorted(
        three + DATES["more"] * year.endswith("+"), key=lambda s: s.split("_")[2]
    )


@cache
def day(scene):
    """The finds of a picture, strongest first: boxes in pixels, and scores."""
    with np.load(HERE / f"dates/{scene}.npz") as file:
        return file["boxes"].astype(float), file["scores"].astype(float)


def gathered(scenes, line):
    """All finds of some pictures with at least a score: boxes, scores, and the number
    of the picture that each is from."""
    some = [(b[s >= line], s[s >= line]) for b, s in map(day, scenes)]
    which = np.repeat(np.arange(len(some)), [len(s) for _, s in some])
    boxes, scores = (np.concatenate(part) for part in zip(*some, strict=True))
    return boxes, scores, which


def middles(boxes):
    return (boxes[:, :2] + boxes[:, 2:]) / 2


def chained(boxes, near):
    """The site of each find if any two finds closer than `near` (m) are the same
    site, and so are their neighbours' neighbours."""
    return density_clustering(middles(boxes), near / METRE, 1)


def lonlat(at):
    """Longitude and latitude of places in pixels of the field."""
    place = FETCH["fields"][DATES["field"]]
    to = Transformer.from_crs(place["epsg"], 4326, always_xy=True)
    x, y = place["corner"]
    return to.transform(x + METRE * at[:, 1], y - METRE * at[:, 0])


def row_of(eye, boxes):
    """The row of `boxes` that each box we looked at is. It stops if one isn't there:
    then the lists have changed, and somebody has to look again."""
    gap = np.abs(np.asarray(eye)[:, None] - boxes[None]).max(-1)
    if gap.min(1).max() > CONFIG["moved"]:
        raise ValueError("a place that we looked at is on no list any more")
    return gap.argmin(1)


def gather(boxes, scores, which, near):
    """The site of each find, the strongest find first: it joins the closest site whose
    middle is within `near` (m) and that has no find of the same picture yet, or else it
    begins a site of its own. A site's middle is the mean of its finds'."""
    at, near = middles(boxes), near / METRE
    site = np.full(len(boxes), -1)
    total, count, seen = np.zeros_like(at), np.zeros(len(at), int), []
    cells = {}  # the sites by a grid of `near`, so that only neighbours are compared
    for k in np.argsort(-scores, kind="stable"):
        r, c = (at[k] // near).astype(int)
        close = [
            s
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            for s in cells.get((r + dr, c + dc), ())
            if which[k] not in seen[s]
        ]
        if close:
            far = np.hypot(*(total[close] / count[close][:, None] - at[k]).T)
            best = far.argmin()
        if close and far[best] < near:
            s = close[best]
            old = tuple((total[s] / count[s] // near).astype(int))
        else:
            s, old = len(seen), None
            seen.append(set())
        site[k] = s
        total[s] += at[k]
        count[s] += 1
        seen[s].add(which[k])
        new = tuple((total[s] / count[s] // near).astype(int))
        if new != old:
            if old is not None:
                cells[old].remove(s)
            cells.setdefault(new, []).append(s)
    return site


def rows(boxes, scores, which, site, pictures):
    """One row a site: the median box of its finds, the number of pictures that have it,
    and its mean score over all pictures, where a picture without it counts zero.
    The strongest first."""
    order = np.argsort(site, kind="stable")
    parts = np.split(order, np.flatnonzero(np.diff(site[order])) + 1)
    box = np.array([np.median(boxes[p], 0) for p in parts])
    days = np.array([len(set(which[p])) for p in parts])
    mean = np.array([scores[p].sum() / pictures for p in parts])
    best = np.argsort(-mean, kind="stable")
    return dict(boxes=box[best], days=days[best], score=mean[best])


def sites(scenes, line=None, near=None):
    """The one list of some pictures."""
    line = CONFIG["line"] if line is None else line
    near = CONFIG["near"] if near is None else near
    finds = gathered(scenes, line)
    return rows(*finds, gather(*finds, near), len(scenes))
