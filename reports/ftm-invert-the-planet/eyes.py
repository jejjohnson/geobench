"""What the satellite and the flasks see of the model's air, as sums over its layers.
Writes `fits/eyes.npz`. Run as

    uv run python eyes.py
"""

from itertools import pairwise

import numpy as np
from world import HERE, MONTHS, floor_of, landed, load

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
OLD = HERE.parent / "ftm-around-the-planet"


def shares(mass, rungs=12):
    """How much of each layer of a column lies in each of `rungs` layers of equal
    weight, the top first; each rung adds up to one   (rungs, layer, column)."""
    total = np.cumsum(mass[::-1], 0) / mass.sum(0)  # from the top down
    high = np.concatenate([0 * total[:1], total[:-1]])
    walls = np.linspace(0, 1, rungs + 1)
    inside = [
        np.clip(np.minimum(total, b) - np.maximum(high, a), 0, None)
        for a, b in pairwise(walls)
    ]
    return np.stack(inside)[:, ::-1] * rungs


def satellite(mass):
    """Each box and day that the satellite saw. Its reading of the model's air is
    `fixed + (sees * x).sum()` over the layers; `low` is the same with the satellite's
    guess for the top of the column."""
    file = np.load(OLD / "data/satellite.npz")
    keep = (file["count"] >= CONFIG["fewest"]) & (file["day"] >= 0)
    day, box = file["day"][keep].astype(int), file["box"][keep].astype(int)
    kernel, guess, weight = (
        file[k][keep].astype(float).T for k in ("kernel", "guess", "weight")
    )
    weight = weight / weight.sum(0)
    part = np.empty((12, 29, len(day)), np.float32)
    for d in range(365):
        here = np.flatnonzero(day == d)
        part[:, :, here] = shares(mass[d].reshape(29, -1)[:, box[here]])
    low = np.arange(12) >= CONFIG["top"]
    see = lambda k: np.einsum("ro,rlo->ol", weight * k, part).astype(np.float32)
    plain = {k: file[k][keep] for k in ("blended", "operational", "albedo", "count")}
    return dict(
        day=day,
        box=box,
        sees=see(kernel),
        fixed=(weight * guess * (1 - kernel)).sum(0),
        sees_low=see(kernel * low[:, None]),
        fixed_low=(weight * guess * (1 - kernel * low[:, None])).sum(0),
        **plain,
    )


def flasks(mass):
    """Each station and month with a flask: the box of the model that it stands in."""
    tall = np.load(OLD / "data/winds.npz")["high"].astype(float).mean(0)
    table = landed("ch4", [CONFIG["year"]] * 2).reset_index()
    at = [
        floor_of(s.lat, s.lon, s.high, tall, mass.mean(0)) for s in table.itertuples()
    ]
    return dict(
        site=table["site"].to_numpy(str),
        month=table["month"].to_numpy() - 1,
        at=np.array(at),
        value=table["value"].to_numpy(),
        lat=table["lat"].to_numpy(),
        lon=table["lon"].to_numpy(),
    )


def means(day, box, value):
    """The mean of each box and month over its days: the keys and the means."""
    key = MONTHS[day] * 3312 + box
    keys, at = np.unique(key, return_inverse=True)
    return keys, at, np.bincount(at, value) / np.bincount(at)


if __name__ == "__main__":
    mass = load(mended=False).mass[:-1]
    eyes = {f"sat_{k}": v for k, v in satellite(mass).items()}
    eyes |= {f"flask_{k}": v for k, v in flasks(mass).items()}
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "fits/eyes.npz", **eyes)
