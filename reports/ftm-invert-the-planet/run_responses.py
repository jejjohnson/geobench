"""What each unknown does to every measurement: one gas for each, carried to the end of
the year. Writes `fits/responses_<group>.npz`, where the group is a month in which the
sources leak (0 to 11), or `others`. Run as

    uv run python run_responses.py <group>
"""

import sys
import time
from itertools import pairwise

import jax.numpy as jnp
import numpy as np
from eyes import means
from straight import air, forward
from world import (
    DAYS,
    HERE,
    MONTHS,
    PPB,
    TG,
    field,
    load,
    losses,
    pattern,
    unknowns,
    weather,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
OLD = HERE.parent / "ftm-around-the-planet"


class Watch:
    """Adds up what the satellite, the flasks and a map of columns see of some gases."""

    def __init__(self, count):
        e = np.load(HERE / "fits/eyes.npz")
        self.day, self.box = e["sat_day"], e["sat_box"]
        self.sees = {"sat": e["sat_sees"], "low": e["sat_sees_low"]}
        self.keys, self.at, _ = means(self.day, self.box, self.day)
        self.many = np.bincount(self.at)
        self.flask, self.month = e["flask_at"].T, e["flask_month"]
        self.sat = {k: np.zeros((count, len(self.keys)), np.float32) for k in self.sees}
        self.ground = np.zeros((count, len(self.month)), np.float32)
        self.column = np.zeros((count, 12, 46, 72), np.float32)
        self.burden = np.zeros((count, 12))

    def look(self, d, x, mass):
        """A day's mean gas   (gas, layer, row, column)."""
        here = np.flatnonzero(self.day == d)
        flat = x.reshape(*x.shape[:2], -1)[:, :, self.box[here]]
        for k, sees in self.sees.items():
            seen = np.einsum("glo,ol->go", flat, sees[here])
            np.add.at(self.sat[k].T, self.at[here], (seen / self.many[self.at[here]]).T)
        m = MONTHS[d]
        now = np.flatnonzero(self.month == m)
        self.ground[:, now] += x[:, *self.flask[:, now]] / DAYS[m]
        gas = (x * mass).sum(1)
        self.column[:, m] += gas / mass.sum(0) / DAYS[m]
        self.burden[:, m] += gas.sum((1, 2)) / PPB / TG / DAYS[m]  # Tg

    def out(self):
        return dict(
            keys=self.keys,
            sat=self.sat["sat"],
            low=self.sat["low"],
            flasks=self.ground,
            column=self.column,
            burden=self.burden,
        )


def leaks(month):
    """A Tg of each unknown source in one month   [ppb kg/s], for each day."""
    one = np.stack([pattern(k, i, month) for k, i in unknowns()])
    tap = np.zeros((len(one), 29, 46, 72), np.float32)
    none = np.zeros_like(tap)
    tap[:, 0] = one * TG / (DAYS[month] * 86400) * PPB
    return dict(
        start=np.zeros_like(tap),
        tap=lambda d, mass: tap if MONTHS[d] == month else none,
        first=int(np.flatnonzero(month == MONTHS)[0]),
        names=[f"{k}:{i}:{month}" for k, i in unknowns()],
    )


def others(loss_oh, below):
    """The run that the maps ask for, corrections of the first air, weaker OH, and
    rival maps."""
    run = np.load(OLD / "fits/whole.npz")
    first, usual = run["days"][0].astype(float), run["means"][:, 0].astype(float)
    belts, fire = CONFIG["belts"], CONFIG["fire"]
    inside = lambda a, b: ((a <= air.ROWS) & (b > air.ROWS))[:, None]
    starts = [first]
    names = ["base"]
    for a, b in pairwise(belts):
        starts.append(CONFIG["start"] * below[0] * inside(a, b))
        names.append(f"start:{a}")
    starts.append(CONFIG["start"] * (1 - below[0]))
    names.append("start:above")
    ground = lambda f: PPB * f
    every = ["wetlands", "cattle", "rice", "waste", "coal", "oil_gas", "other"]
    every += ["fires", "termites", "seeps", "reservoirs"]
    taps = [ground(sum(field(n) for n in every) - field("soils"))]
    taps += [np.zeros((12, 46, 72))] * (len(starts) - 1)
    for name, (more, less) in CONFIG["rivals"].items():
        taps.append(ground(sum(map(field, more)) - sum(map(field, less))))
        names.append(f"rival:{name}")
    weak = []
    for a, b in pairwise(fire):
        for s, months in enumerate(CONFIG["seasons"]):
            on = np.isin(np.arange(12), months)[:, None, None, None]
            weak.append(CONFIG["weaker"] * loss_oh * usual * on * inside(a, b))
            names.append(f"oh:{a}:{s}")
    weak, taps = np.stack(weak), np.stack(taps)
    start = np.zeros((len(names), 29, 46, 72))
    start[: len(starts)] = starts

    def tap(d, mass):
        out = np.zeros_like(start)
        out[: len(taps), 0] = taps[:, MONTHS[d]]
        out[len(taps) :] = weak[:, MONTHS[d]] * mass
        return out

    return dict(start=start, tap=tap, first=0, names=names)


def main(group):
    winds = load()
    warm, below = weather()
    by_oh, above = losses(warm, below)
    loss = by_oh + above
    job = others(by_oh, below) if group == "others" else leaks(int(group))
    watch, began = Watch(len(job["names"])), time.time()
    x = jnp.asarray(job["start"], jnp.float32)
    for d in range(job["first"], 365):
        today = air.day_of(winds, d, jnp.float32)
        tap = jnp.asarray(job["tap"](d, winds.mass[d]), jnp.float32)
        gone = jnp.broadcast_to(jnp.asarray(loss[MONTHS[d]], jnp.float32), x.shape)
        x, mean = forward(x, today, tap, gone)
        watch.look(d, np.asarray(mean), winds.mass[d])
        if d % 30 == 0:
            print(d, round(time.time() - began), float(x[0].max()), flush=True)
    np.savez_compressed(
        HERE / f"fits/responses_{group}.npz", names=job["names"], **watch.out()
    )


if __name__ == "__main__":
    main(sys.argv[1])
