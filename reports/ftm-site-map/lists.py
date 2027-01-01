"""Three lists of the pads on the test ground, and the places that any of them has: the
map of volunteers, the merged finds of 23.1, and the pads that the network of
Ramachandran et al. (2024) found."""

import json

import numpy as np
from fields import HERE as FIELDS, Field
from fit_where import part
from merging import HERE, METRE, middles, scenes_of, sites
from read_dates import CONFIG as DATES
from scores import inside, matched

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NAMES = ("map", "finds", "theirs")


def experts(field=None):
    """What Ramachandran et al. published: of each picture that their experts drew in,
    and of each pad their network found."""
    with open(FIELDS / "experts.json") as file:
        return json.load(file)[field or DATES["field"]]


def three(ground=None):
    """The three lists on the test ground, or on another piece (top, left, bottom,
    right), as boxes in pixels of the field."""
    ground = part("test") if ground is None else ground
    here = lambda b: b[inside(b, *ground)]
    ours = sites(scenes_of(CONFIG["year"]), line=CONFIG["lowest"])
    return dict(
        map=here(Field(DATES["field"]).boxes),
        finds=here(ours["boxes"][ours["score"] >= CONFIG["line"]]),
        theirs=here(np.array(experts()["found"])[:, :4]),
    )


def paired(a, b):
    """The box of `b` that is the same place as each of `a`, or -1: one that overlaps
    it, or else the closest one that is left, if their middles are near."""
    out = matched(a, b)
    free = np.setdiff1d(np.arange(len(b)), out)
    left = np.flatnonzero(out < 0)
    gap = middles(a[left])[:, None] - middles(b[free])[None]
    far = np.hypot(gap[..., 0], gap[..., 1]) * METRE
    for i, j in np.argwhere(far < CONFIG["near"])[
        np.argsort(far[far < CONFIG["near"]], kind="stable")
    ]:
        if out[left[i]] < 0 and free[j] not in out:
            out[left[i]] = free[j]
    return out


def together(lists):
    """Every place once: the box of the first list that has it, and its row in each
    list, or -1 in a list without it."""
    boxes, rows = np.empty((0, 4)), np.empty((0, len(lists)), int)
    for k, more in enumerate(lists.values()):
        same = paired(more, boxes) if len(boxes) else np.full(len(more), -1)
        old, new = np.flatnonzero(same >= 0), np.flatnonzero(same < 0)
        rows[same[old], k] = old
        fresh = np.full((len(new), len(lists)), -1)
        fresh[:, k] = new
        boxes, rows = np.concatenate([boxes, more[new]]), np.concatenate([rows, fresh])
    return boxes, rows


def looked():
    """The places that we looked at one by one: their box, and `pad`, `none` (not a pad,
    or a part of one that is listed) or `unclear`."""
    with open(HERE / "looked/lists.json") as file:
        table = json.load(file)
    return np.array([row["box"] for row in table]), np.array([r["we"] for r in table])
