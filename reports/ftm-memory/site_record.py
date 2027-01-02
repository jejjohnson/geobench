"""The gas site of chapter 27: its leaks, minute by minute, and when one could be seen."""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
TAILS = np.array([(1 - CONFIG["level"]) / 2, (1 + CONFIG["level"]) / 2])
DAY = 1440  # minutes


def load():
    """The record, with `on`: the minutes in which any leak is seen, and `hour`: the hour
    of the site's clock of each minute, from 0 to 24."""
    with np.load(HERE / "data/site.npz") as f:
        site = dict(f)
    n = len(site["reading"])
    site["hour"] = (site["start"] / 3600 - CONFIG["behind"] + np.arange(n) / 60) % 24
    site["behind"] = CONFIG["behind"]
    site["on"] = covered(n, site["first"], site["last"])
    return site


def covered(n, first, last):
    """The minutes from `first` to `last` of any of the stretches."""
    steps = np.zeros(n + 1, int)
    np.add.at(steps, first, 1)
    np.add.at(steps, np.asarray(last) + 1, -1)
    return np.cumsum(steps[:-1]) > 0


def leaks_of(first, last, sees, join):
    """The leaks of one machine as (first, last) minutes. With `join`, two leaks are one
    if nothing could be seen in the pause between them."""
    seen = np.r_[0, np.cumsum(sees)]
    out = []
    for a, b in zip(first, last, strict=True):
        if join and out and seen[a] - seen[out[-1][1] + 1] <= CONFIG["hidden"]:
            out[-1][1] = b
        else:
            out.append([a, b])
    return np.array(out).reshape(-1, 2)


def by_machine(site, join=True):
    """The leaks of each machine."""
    return [
        leaks_of(site["first"][m], site["last"][m], site["sees"][k], join)
        for k, m in ((k, site["source"] == k) for k in range(len(site["sources"])))
    ]


def quiet(leaks, minutes):
    """The minutes in which a new leak would be noticed: none is on, and the last one
    ended a while ago. The minute in which a leak begins counts too."""
    free = np.ones(minutes, bool)
    for a, b in np.concatenate(leaks):
        free[a + 1 : b + 1 + CONFIG["rest"]] = False
    return free


def law_of(total):
    """The share of each try, from the logarithms of their chances."""
    law = np.exp(total - total.max())
    return law / law.sum()


def ends(values, law):
    """The middle of some values and their range, if `law` holds the share of each."""
    order = np.argsort(values)
    at = np.searchsorted(law[order].cumsum(), [TAILS[0], 0.5, TAILS[1]])
    return values[order][np.minimum(at, len(values) - 1)]


def save(name, values):
    """Write `fits/<name>.json`."""
    plainly = lambda x: x.tolist() if hasattr(x, "tolist") else str(x)
    text = json.dumps(values, indent=1, allow_nan=False, default=plainly)
    (HERE / f"fits/{name}.json").write_text(text)
