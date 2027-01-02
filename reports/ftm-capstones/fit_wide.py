"""The fourth satellite of 35.2: TROPOMI's days over the well, turned into the wind and
averaged, while the well leaked and while it didn't, here and at places around it."""

import sys

import numpy as np
from shelf import HERE, REPORTS, save

from geobench.tutorials.settings import read_settings


sys.path.append(str(REPORTS / "ftm-planet-plumes"))

import stack  # isort: skip
from stack import CONFIG as STACK  # isort: skip


CONFIG = read_settings(__file__)
KM = 111.2  # a degree of latitude


def passes(north, east):
    """The looks at a place, km away from the well, in the form that `stack` reads."""
    lat0 = CONFIG["at"][0] + north / KM
    wide = KM * np.cos(np.radians(CONFIG["at"][0]))
    lon0 = CONFIG["at"][1] + east / wide
    with np.load(HERE / "data/wide.npz") as f:
        d = dict(f)
    x = np.stack([(d["longitude"] - lon0) * wide, (d["latitude"] - lat0) * KM], 1)
    orbit, out = d["minute"] // CONFIG["orbit"], []
    for o in np.unique(orbit):
        m = orbit == o
        near = np.hypot(*x[m].T) < STACK["near"]
        if near.sum() < STACK["least"]:
            continue
        wind = np.array([d[n][m][near].mean() for n in ("east", "north")])
        if np.hypot(*wind) < STACK["calm"]:
            continue
        gas, minute = d["gas"][m], np.datetime64(int(d["minute"][m][0]), "m")
        day = str(minute.astype("datetime64[D]"))
        out.append(dict(x=x[m], gas=gas - np.median(gas), wind=wind, day=day))
    return out


def leaking(look):
    return CONFIG["leak"][0] <= look["day"] <= CONFIG["leak"][1]


def compare(looks, rng):
    """t/h while the well leaked and while it didn't, each less the ground's own part."""
    parts = [[look for look in looks if leaking(look) is on] for on in (True, False)]
    got = []
    for part in parts:
        raw, ground, sd = stack.rate(part, rng)
        got.append(dict(rate=raw - ground, sd=sd, looks=len(part)))
    return parts, *got


def picture(looks):
    way, speed = (
        stack.angle(looks),
        np.array([np.hypot(*look["wind"]) for look in looks]),
    )
    cells, gas, of = stack.turned(looks, way)
    return stack.average(cells, gas, speed[of])


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    rows, pictures = [], {}
    for north, east in [(0, 0), *CONFIG["around"]]:
        (on, off), during, outside = compare(passes(north, east), rng)
        put = stack.leak(off, CONFIG["put"], rng)
        raw, ground, _ = stack.rate(put, rng)
        rows.append(
            dict(
                place=[north, east],
                during=during,
                outside=outside,
                more=during["rate"] - outside["rate"],
                back=(raw - ground - outside["rate"]) / CONFIG["put"],
            )
        )
        if not pictures:
            pictures = dict(on=picture(on), off=picture(off))
    more = np.array([r["more"] for r in rows])
    save(
        "wide",
        dict(
            rows=rows,
            more=more[0],
            elsewhere=float(more[1:].std(ddof=1)),
            middle=float(more[1:].mean()),
            back=float(np.mean([r["back"] for r in rows])),
            along=stack.ALONG,
            across=stack.ACROSS,
            **pictures,
        ),
    )
