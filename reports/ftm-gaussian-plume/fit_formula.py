"""The numbers of tutorial 3.1: from carrying and mixing to the plume, and what 68 real
releases say of each step."""

import numpy as np
from grass import (
    ARCS,
    CONFIG as GRASS,
    HEIGHTS,
    profile,
    quantiles,
    releases,
    save,
    wind_at,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
RANGE = GRASS["likely"]


def shapes(d):
    """Every arc with its width taken as one and its gas as one: what is left is the
    shape, and how heavy its tails are (3 for a bell)."""
    x = np.linspace(
        -CONFIG["shape"]["to"], CONFIG["shape"]["to"], CONFIG["shape"]["points"]
    )
    rows, tails, where = [], [], []
    for k in np.flatnonzero(d["whole"]):
        for a, (along, gas) in enumerate(d["plumes"][k]):
            s = (along - d["middle"][k, a]) / d["wide"][k, a]
            rows.append(np.interp(x, s, gas * d["wide"][k, a] / d["under"][k, a], 0, 0))
            tails.append((gas @ s**4) / gas.sum())
            where.append((k, a))
    rows, tails = np.array(rows), np.array(tails)
    bell = np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi)
    step = x[1] - x[0]
    # the gas that lies in another place than the bell says
    moved = lambda row: 0.5 * np.abs(row - bell).sum() * step
    return dict(
        x=x,
        bell=bell,
        mean=rows.mean(0),
        likely=np.quantile(rows, RANGE, 0),
        count=len(rows),
        tails=quantiles(tails),
        moved=quantiles([moved(r) for r in rows]),
        moved_mean=float(moved(rows.mean(0))),
    )


def growth(d):
    """How the width and the strongest smell change with the distance: the slopes of the
    logarithms, and the mixing K = U σ² / 2x that the formula would need."""
    good = d["whole"]
    x = np.log(ARCS / ARCS[0])
    slope = lambda v: np.polyfit(x, np.log(v[good]).T, 1)[0]
    mixing = d["speed"][:, None] * d["wide"] ** 2 / (2 * ARCS)
    out = {}
    for name, here in dict(day=d["day"][good], night=~d["day"][good]).items():
        out[name] = dict(
            count=int(here.sum()),
            wide=quantiles(slope(d["wide"])[here]),
            peak=quantiles(slope(d["peak"])[here]),
            mixing=np.median(mixing[good][here], 0),
            more=quantiles((mixing[:, -1] / mixing[:, 0])[good][here]),
        )
    return out


def wall(d):
    """The gas that blows through an upright wall at 100 m, against the gas let out. The
    arc says how much there is at 1.5 m, the towers how it changes with height, and the
    mast how fast each height moves."""
    rule, a = CONFIG["wall"], list(ARCS).index(CONFIG["wall"]["arc"])
    z = np.linspace(rule["from"], HEIGHTS[-1], rule["points"])
    low = list(HEIGHTS).index(GRASS["sampler"])
    rows = []
    for k in np.flatnonzero(d["whole"]):
        up = profile(d["towers"][k])
        if up is None:
            continue
        up = up / up[low]
        wind = wind_at(d["wind"][k])
        flow = np.trapezoid(wind(z) * np.interp(z, HEIGHTS, up), z)
        plain = np.trapezoid(np.interp(z, HEIGHTS, up), z) * wind(GRASS["low"])
        part = d["under"][k, a] / 1000 / d["rate"][k]  # mg to g
        rows.append(
            dict(
                run=str(d["runs"][k]),
                day=bool(d["day"][k]),
                found=float(flow * part),
                one_wind=float(plain * part),
                top=float(up[-1] / up.max()),
            )
        )
    found = np.array([r["found"] for r in rows])
    top = np.array([r["top"] for r in rows]) >= rule["over"]
    log = np.log(found[~top])
    return dict(
        rows=rows,
        count=len(rows),
        inside=int((~top).sum()),
        middle=float(np.median(found[~top])),
        near=float(np.mean(np.abs(found[~top] - 1) <= rule["near"])),
        likely=np.quantile(found[~top], RANGE).tolist(),
        scatter=float(np.std(log)),
        one_wind=float(np.median(np.array([r["one_wind"] for r in rows])[~top])),
    )


def along_wind():
    """The formula against the exact answer for a steady mixing that also works along
    the wind: what the formula says over the exact one, at the side of the plume where the
    bell has one width."""
    narrow = np.array(CONFIG["narrow"])  # width over distance
    far = np.sqrt(1 + narrow**2)
    exact = np.exp(-(far - 1) / narrow**2) / far
    return dict(narrow=narrow, over=np.exp(-0.5) / exact)


def shown(d):
    out = []
    for run, words in CONFIG["shown"].items():
        k = list(d["runs"]).index(str(run))
        arcs = []
        for a, (along, gas) in enumerate(d["plumes"][k]):
            arcs.append(
                dict(
                    along=along - np.pi / 2 * ARCS[a],  # from the line to the north
                    gas=gas,
                    under=d["under"][k, a],
                    middle=d["middle"][k, a] - np.pi / 2 * ARCS[a],
                    wide=d["wide"][k, a],
                    peak=d["peak"][k, a],
                )
            )
        out.append(
            dict(
                run=str(run),
                words=words,
                when=str(d["when"][k]),
                rate=d["rate"][k],
                wind=d["speed"][k],
                arcs=arcs,
            )
        )
    return out


if __name__ == "__main__":
    d = releases()
    good = d["whole"]
    save(
        "formula",
        dict(
            arcs=ARCS,
            count=len(good),
            whole=int(good.sum()),
            shown=shown(d),
            shape=shapes(d),
            growth=growth(d),
            widths=[
                dict(
                    run=str(d["runs"][k]),
                    day=bool(d["day"][k]),
                    wide=d["wide"][k],
                    peak=d["peak"][k] / d["rate"][k],
                )
                for k in np.flatnonzero(good)
            ],
            wall=wall(d),
            narrow=along_wind(),
            narrowest=quantiles((d["wide"] / ARCS)[good].ravel(), (0.5, 0.9, 1.0)),
        ),
    )
