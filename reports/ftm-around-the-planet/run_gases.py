"""The long runs that the pages share: a group of gases at once, for some years of the
same winds. Writes the last year to `fits/<group>.npz`. Run as

    uv run python run_gases.py <group>
"""

import sys
import time

import jax.numpy as jnp
import numpy as np
from air import HERE, carry, day_of, load
from burn import MONTHS, losses, weather
from planet import PPB, PPT, SECONDS, maps

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def taps(names):
    """Twelve maps of what some sources let out together   [kg/s]. Soils take in."""
    out = np.zeros((12, 46, 72))
    for name in names:
        name, _, model = name.partition(":")
        field = maps(name)
        if field.ndim == 4:  # models of the wetlands
            field = field[int(model)] if model else field.mean(0)
        out += -field if name == "soils" else field
    return out


def methane(group):
    """What comes in, what goes and the first air of each gas of a group."""
    loss = sum(losses(*weather()))
    first = maps("first") * CONFIG["first"] / maps("first")[0].mean()
    steady = lambda x: np.broadcast_to(x.mean(0), x.shape)
    more, gone, start = [], [], []
    for job in group["gases"].values():
        flat = job.get("steady", [])
        tap = taps(job["taps"]) * PPB
        more.append(steady(tap) if "taps" in flat else tap)
        gone.append(steady(loss) if "loss" in flat else loss)
        start.append(first if group["air"] else 0 * first)
    return np.stack(more), np.stack(gone), np.stack(start)


def run(group, kind):
    """All years of a group: the last one as means over the months and days of it."""
    air = load()
    if group["kind"] == "methane":
        more, gone, start = methane(group)
    else:  # one heavy gas from the ground that nothing takes, and a clock
        heavy = maps("sf6")[0] * CONFIG["heavy"] * 1e6 / SECONDS / maps("sf6")[0].sum()
        more = np.broadcast_to(heavy * PPT, (1, 12, 46, 72))
        gone = np.zeros((1, 12, 29, 46, 72))
        start = np.zeros((1, 29, 46, 72))
    clock = group["kind"] == "clock"
    if clock:  # every box gets a year older in a year, but the ground is always new
        gone[:, :, 0] = 1.0
    options = {k: group[k] for k in ("with_storms", "with_stirring") if k in group}
    x, month = jnp.asarray(start, kind), None
    means, days, years, began = 0, [], [], time.time()
    count = np.bincount(MONTHS)
    for year in range(group["years"]):
        last = year == group["years"] - 1
        means = np.zeros((12, *start.shape), np.float32)
        for d in range(365):
            if MONTHS[d] != month:
                month = MONTHS[d]
                loss = jnp.asarray(gone[:, month], kind)
                tap = np.zeros(start.shape)
                tap[:, 0] = more[:, month]
                tap = jnp.asarray(tap, kind)
            if clock:
                tap = jnp.asarray(air.mass[d][None] / SECONDS, kind)
            x, mean = carry(x, day_of(air, d, kind), tap, loss, **options)
            mean = np.asarray(mean, np.float32)
            means[month] += mean / count[month]
            if last and group.get("days"):
                days.append(mean[0])
        old = (np.asarray(x) * air.mass[-1]).sum((1, 2, 3)) / air.mass[-1].sum()
        years.append(old)
        print(year, np.round(old, 4)[:4], round(time.time() - began), flush=True)
    out = dict(
        means=means, years=np.array(years), names=list(group.get("gases", ["x"]))
    )
    if days:
        out["days"] = np.stack(days)
    return out


if __name__ == "__main__":
    name = sys.argv[1]
    job = CONFIG["groups"][name]
    (HERE / "fits").mkdir(exist_ok=True)
    out = run(job, np.float64 if job.get("double") else np.float32)
    np.savez_compressed(HERE / f"fits/{name}.npz", **out)
