"""The numbers of tutorial 32.1: thin boxes at the poles, a wind that adds up, and a
puff that goes around the world."""

import jax
import jax.numpy as jnp
import numpy as np
from air import (
    AREA,
    COLUMNS,
    DAY,
    DT,
    LAT,
    RADIUS,
    ROWS,
    WIDE,
    Air,
    cap,
    carry,
    day_of,
    gathers,
    load,
    mend,
    slope,
    sweep,
)
from planet import PPB, column, landing, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def thin(air):
    """How wide the boxes are, and the longest step that the year's winds allow."""
    speed = np.zeros(46)
    for d in range(365):
        flow = np.abs(air.east[d])
        weight = np.minimum(air.mass[d], np.roll(air.mass[d], -1, -1))
        speed = np.maximum(speed, (flow / weight).max((0, 2)))  # boxes a second
    speed[[0, -1]] = np.nan
    return dict(lat=ROWS, wide=WIDE / 1e3, longest=1 / speed / 60, step=DT / 60)


def gap(flows, air, d):
    """How much more air flows out of each column in a day than its weight allows, as a
    share of the column."""
    gone = gathers(np.array(flows.east[d], float), np.array(flows.north[d], float))
    need = (air.mass[d + 1] - air.mass[d]).sum(0)
    return (gone.sum(0) * DAY + need) / air.mass[d].sum(0)


def even(raw, air):
    """An evenly mixed gas, and what the numbers make of it."""
    level, days = CONFIG["level"], CONFIG["even_days"]
    bad = good = jnp.full((1, 29, 46, 72), level)
    seen, worst, steady = [], [0.0], [0.0]
    for d in range(days):
        # the gas leaves with air that the weight says is still there
        lost = jnp.asarray(gap(raw, air, d) / DAY) * jnp.ones_like(bad)
        bad, _ = carry(bad, day_of(air, d), 0 * bad, lost)
        good, _ = carry(good, day_of(air, d), 0 * good, 0 * good)
        off = column(np.asarray(bad), air.mass[d + 1])[0] - level
        seen.append(off)
        worst.append(float(np.sqrt((off**2 * AREA).sum() / AREA.sum())))
        steady.append(float(np.abs(np.asarray(good) - level).max()))
    return dict(
        seen=np.array(seen),
        bad=worst,
        good=steady,
        level=level,
        belt=float(np.sqrt((seen[0][18:28] ** 2).mean())),  # within 20 degrees
    )


def push(raw, air):
    """How hard the wind is pushed to make it add up   [m/s]."""
    across = RADIUS * np.cos(np.deg2rad(LAT[1:-1])) * np.deg2rad(5)
    days = range(0, 365, CONFIG["every"])
    wind, nudge, off = [], [], []
    for d in days:
        dense = (air.mass[d][:, 1:] + air.mass[d][:, :-1]) / 2
        depth = dense / ((AREA[1:] + AREA[:-1]) / 2)  # kg/m2
        per = 1 / depth / across[:, None]  # kg/s to m/s
        wind.append(air.north[d] * per)
        nudge.append((air.north[d].astype(float) - raw.north[d]) * per)
        off.append(gap(raw, air, d))
    weight = ((AREA[1:] + AREA[:-1]) / 2)[None, None]
    rms = lambda v: float(np.sqrt((np.array(v) ** 2 * weight).mean() / weight.mean()))
    off = np.array(off)
    row = lambda v: np.sqrt((np.array(v, np.float32) ** 2).mean((0, 1, 3)))
    return dict(
        lat=LAT[1:-1],
        wind_by_row=row(wind),
        nudge_by_row=row(nudge),
        wind=rms(wind),
        nudge=rms(nudge),
        gap=float(np.sqrt((off**2 * AREA).sum() / AREA.sum() / len(off))),
        gap_by_row=np.sqrt((off**2).mean((0, 2))),
    )


def turning(angle):
    """Flows of air that turns like a solid ball, with its axis tilted, from a
    streamfunction at the corners   [kg/s for 1 kg/m2]."""
    spin = 2 * np.pi / (CONFIG["ball"]["days"] * DAY)
    tilt = np.deg2rad(angle)
    lat, lon = np.deg2rad(LAT)[:, None], np.deg2rad(COLUMNS - 2.5)[None]
    psi = np.sin(lat) * np.cos(tilt) - np.cos(lat) * np.cos(lon) * np.sin(tilt)
    psi = -(RADIUS**2) * spin * psi  # m2/s, at the south-west corners
    east = -(psi[1:] - psi[:-1])  # through the west wall
    north = np.roll(psi, -1, 1) - psi
    return np.roll(east, -1, 1), north[1:-1]


def ball(angle, limited):
    """A round hill that is carried once around the world."""
    c = CONFIG["ball"]
    east, north = turning(angle)
    steps = c["steps"]
    east, north = (jnp.asarray(f) * c["days"] * DAY / steps for f in (east, north))
    north = jnp.concatenate([north, jnp.zeros((1, 72))])
    lat, lon = np.deg2rad(ROWS)[:, None], np.deg2rad(COLUMNS)[None]
    at = np.deg2rad(c["from"])
    near = np.sin(at[0]) * np.sin(lat) + np.cos(at[0]) * np.cos(lat) * np.cos(
        lon - at[1]
    )
    far = np.arccos(np.clip(near, -1, 1)) / np.deg2rad(c["size"])
    hill = jnp.asarray(np.where(far < 1, (1 + np.cos(np.pi * far)) / 2, 0))
    steep = slope if limited else (lambda x, axis: 0 * x)
    poles = jnp.array([0, -1])

    def one(state, _):
        x, m = state
        x, m = sweep(x, m, east, -1, steep(x, -1))
        bent = steep(x, -2).at[poles].set(0)
        x, m = sweep(x, m, north, -2, bent)
        x, m = cap(x, m)
        return (x, m), None

    start = (hill, jnp.asarray(AREA))
    (x, m), _ = jax.lax.scan(one, start, None, steps)
    weight = np.asarray(m) / m.sum()
    off, whole = np.asarray(x - hill), np.asarray(hill)
    return dict(
        start=hill,
        end=x,
        top=float(x.max() / hill.max()),
        low=float(x.min()),
        off=float(np.sqrt((off**2 * weight).sum() / (whole**2 * weight).sum())),
        total=float((x * m).sum() / (hill * AREA).sum() - 1),
    )


def puffs(air):
    """A puff from each place, let out on the first day, and its column day by day."""
    c = CONFIG["puffs"]
    places = np.array(list(c["places"].values()))
    more = np.stack([landing(*p) for p in places]) * c["size"] * 1e9 / DAY  # kg/s
    more = more[:, None] * PPB
    first = np.zeros((len(places), 29, 46, 72))
    first[:, 0] = more[:, 0]
    x, out, days = jnp.zeros_like(jnp.asarray(first)), [], []
    row = (ROWS > 0)[:, None]
    share = []
    for d in range(max(c["days"])):
        x, _ = carry(
            x, day_of(air, d), jnp.asarray(first if d == 0 else 0 * first), 0 * x
        )
        gas = np.asarray(x) * air.mass[d + 1]
        share.append((gas * row).sum((1, 2, 3)) / gas.sum((1, 2, 3)))
        seen = column(np.asarray(x), air.mass[d + 1])
        if d + 1 in c["days"]:
            out.append(seen)
            days.append(d + 1)
    return dict(
        days=days,
        seen=np.array(out).transpose(1, 0, 2, 3),  # ppb
        north=np.array(share).T,
        places=c["places"],
        even=float(c["size"] * 1e9 * PPB / air.mass[-1].sum()),
        total=float(gas[0].sum() / (c["size"] * 1e9 * PPB)),
    )


def parts():
    """The same puff on winds of three hours and on their mean over each day."""
    c = CONFIG["by_parts"]
    east, north, mass = load(parts=True)
    nothing = np.zeros_like(mass[:-1, 1:])
    fine = Air(east, north, mass, nothing, nothing)
    few = len(east) // 8
    mean = lambda f: f[: few * 8].reshape(few, 8, *f.shape[1:]).mean(1)
    whole = mass[::8]
    rough_east, rough_north, _ = mend(mean(east), mean(north), whole)
    rough = Air(rough_east, rough_north, whole, nothing[:few], nothing[:few])
    place = landing(*c["place"]) * np.ones((29, 46, 72))
    start = jnp.asarray((place * (np.arange(29) < c["layers"])[:, None, None])[None])
    # an eighth of a day is a day for `carry`: eight times less flow
    eighth = lambda d: (
        *(jnp.asarray(f[d], float) / 8 for f in (fine.east, fine.north)),
        *(jnp.asarray(v, float) for v in (mass[d], mass[d + 1])),
        *(jnp.asarray(nothing[0], float),) * 2,
    )
    a = b = start
    for d in range(c["days"]):
        for p in range(8):
            a, _ = carry(a, eighth(8 * d + p), 0 * a, 0 * a)
        b, _ = carry(b, day_of(rough, d), 0 * b, 0 * b)
    a, b = (column(np.asarray(v), whole[c["days"]])[0] for v in (a, b))
    return dict(
        fine=a,
        rough=b,
        alike=float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
        off=float(np.sqrt(((a - b) ** 2 * AREA).sum() / (a**2 * AREA).sum())),
        days=c["days"],
        place=c["place"],
    )


def main():
    raw, air = load(mended=False), load()
    numbers = dict(
        thin=thin(air),
        even=even(raw, air),
        push=push(raw, air),
        ball={
            f"{a}": {w: ball(a, k) for w, k in (("first", False), ("limited", True))}
            for a in CONFIG["ball"]["angles"]
        },
        puffs=puffs(air),
        parts=parts(),
    )
    save("globe", numbers)


if __name__ == "__main__":
    main()
