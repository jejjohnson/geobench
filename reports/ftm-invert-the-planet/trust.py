"""How far each measurement is trusted: the problem of 2019 with its variances, which
every way of inverting shares."""

import numpy as np
from beliefs import apart
from inverse import ends, invert, problem

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def real(runs, crowd=None, eye=None, **how):
    """The measurements of 2019 with their variances. The satellite's is that of what is
    left after a first fit, times `crowd`, since boxes next to each other are wrong
    together. A station's is that of its own months around the first fit. With an `eye`,
    "sat" or "flasks", the other one isn't in the problem and has no say in the
    variances."""
    p = problem(runs, **how)
    p = p.take(~np.isin(p.site, CONFIG["leave_out"]))
    if eye:
        p = p.take(p.sat if eye == "sat" else ~p.sat)
    crowd = CONFIG["crowd"] if crowd is None else crowd
    p.r[:] = 15.0**2 * crowd
    for _ in range(CONFIG["rounds"]):
        q, _ = invert(p)
        left = p.y - p.h @ q
        if p.sat.any():
            p.r[p.sat] = np.mean(left[p.sat] ** 2) * crowd
        for site in np.unique(p.site[~p.sat]):
            here = ~p.sat & (p.site == site)
            p.r[here] = (
                max(np.mean(left[here] ** 2), CONFIG["ground"]) * CONFIG["months"]
            )
    return p


def settled(runs, p):
    """The closed answer for the first air and the satellite's offsets."""
    q, _ = invert(p)
    belts = ends(p)[1]
    return dict(offsets=q[belts], start=q[ends(p)[0].stop : belts.start])


def alike(p, left):
    """How alike the satellite's misses are for two boxes some way apart and for two
    months, and how many readings say the same thing because of it."""
    box, month, walls = p.site[p.sat].astype(int), p.month[p.sat], CONFIG["walls"]
    miss = np.full((12, 3312), np.nan)
    miss[month, box] = left[p.sat] / np.sqrt(np.mean(left[p.sat] ** 2))
    which = np.digitize(apart(), walls) - 1  # 0 is the box itself
    both, pairs = np.zeros(len(walls)), np.zeros(len(walls))
    for row in miss:
        here = np.flatnonzero(np.isfinite(row))
        bins = which[np.ix_(here, here)].ravel()
        both += np.bincount(bins, np.outer(row[here], row[here]).ravel(), len(walls))
        pairs += np.bincount(bins, minlength=len(walls))
    near = (both / pairs)[:-1]  # the last bin is everything farther away
    later = [float(np.nanmean(miss[k:] * miss[: 12 - k])) for k in range(1, 4)]
    return dict(
        walls=walls,
        near=near,
        later=later,
        around=float(both[:-1].sum() / len(box)),
        months=1 + 2 * sum(later),
    )
