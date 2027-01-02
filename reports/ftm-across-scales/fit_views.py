"""The numbers of tutorial 30.1: one field of emission and three kinds of satellite. First
what each of them really saw of one box, then the same with a made field whose truth we
know."""

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from field import (
    CONFIG as FIELD,
    EAST,
    HERE,
    NORTH,
    ROWS,
    SIZE,
    SOUTH,
    TOTAL,
    WEST,
    afternoons,
    chance,
    eyes,
    km,
    make_field,
    on_squares,
    read_sites,
    square,
    up,
    whole,
)
from flights import chance as plane_chance, middle_line
from fit_account import survey
from views import guess, map_of, point_map, readings

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
BLOCKS = CONFIG["blocks"]
SPAN = CONFIG["range"]


EYES = eyes()


def tanager():
    """The leaks that Tanager-1 found in the box, and how often it looked at each square of a
    fine grid (inside the bounds of its pictures, which are a bit larger than the pictures)."""
    with np.load(HERE.parent / "ftm-planet-plumes/data/sharp.npz") as held:
        d = {k: held[k] for k in held.files}
    mine = (d["instrument"] == "tan") & (square(km(d["latitude"], d["longitude"])) >= 0)
    step = CONFIG["step"]
    lon, lat = np.meshgrid(
        np.arange(WEST + step / 2, EAST, step), np.arange(SOUTH + step / 2, NORTH, step)
    )
    looks = np.zeros(lon.shape)
    for west, south, east, north in d["look_bounds"][
        (d["look_of"] == 0) & d["look_clear"]
    ]:
        looks += (lon > west) & (lon < east) & (lat > south) & (lat < north)
    rate = d["rate"][mine]
    known = np.isfinite(rate)
    at = km(d["latitude"][mine], d["longitude"][mine])
    n = np.maximum(looks.ravel()[square(at, step)], 1)
    rate = np.where(known, rate, np.nanmean(rate))
    fine = square(km(lat, lon).reshape(-1, 2))
    each = np.bincount(fine, looks.ravel()) / np.bincount(fine)
    return dict(
        at=at, rate=rate, n=n, each=each, looks=float(looks.mean()), unsized=int((~known).sum()),
        gas=float((rate / n).sum()), days=sorted(str(t)[:10] for t in d["time"][mine]),
    )  # fmt: skip


def real():
    """One box as four instruments saw it."""
    s = survey()
    at = km(s["lat"], s["lon"])
    here = square(at) >= 0
    n, p = s["at"].sum(0), plane_chance(s["rate"], s["wind"], middle_line())
    large = s["rate"] >= CONFIG["cut"]
    t = tanager()
    with np.load(HERE / "data/methanesat.npz") as held:
        m = {k: held[k] for k in held.files}
    there = np.isfinite(m["rate"]).mean(1) > CONFIG["covered"]
    rate = m["rate"][there]
    some = np.isfinite(rate)
    mean = np.nansum(rate, 0) / np.maximum(some.sum(0), 1)
    wide = json.loads((TOTAL / "fits/wide.json").read_text())["maps"]
    answer = np.array(wide["answer"])
    axes = [
        first + step * np.arange(n)
        for (first, step), n in zip(
            (wide["lats"], wide["lons"]), answer.shape, strict=True
        )
    ]
    lat, lon = np.meshgrid(*axes, indexing="ij")
    k = square(km(lat, lon), FIELD["large"])
    globe = np.zeros(k.max() + 1)
    globe[k[k >= 0]] = answer[k >= 0]
    best = int(np.argmax(np.nansum(rate, 1)))
    return dict(
        plane=dict(
            at=at[here].round(1).tolist(),
            rate=(s["rate"][here]).round().tolist(),
            seen=float((s["rate"] / n)[here].sum() / 1e3),
            large=float((s["rate"] / n / p)[here & large].sum() / 1e3),
        ),
        tanager=dict(
            at=t["at"].round(1).tolist(), rate=(t["rate"] * 1e3).round().tolist(),
            plumes=len(t["rate"]), unsized=t["unsized"], looks=t["looks"], gas=t["gas"],
            first=t["days"][0], last=t["days"][-1],
        ),
        methanesat=dict(
            pictures=int(there.sum()),
            days=[str(d)[:10] for d in m["time"][there]],
            # a picture that saw a part of the box stands for all of it
            totals=(np.nansum(rate, 1) / some.mean(1)).tolist(),
            total=float(mean.sum()), map=mean.tolist(),
            extra=m["extra"][there][best].tolist(), day=str(m["time"][there][best])[:10],
        ),
        globe=dict(map=globe.tolist(), total=float(globe.sum())),
    )  # fmt: skip


def one(k):
    """One made field through the eyes of all three."""
    rng = np.random.default_rng([CONFIG["seed"], 0, k])
    sites, gas = read_sites()
    field = make_field(sites, gas, rng)
    truth = whole(field, sites)
    looks = CONFIG["looks"]
    maps, seen = point_map(field, looks["point"], rng)
    out = {"point": (maps[0], np.mean(maps, 0))}
    first = {}
    for name, eye in EYES.items():
        normal = pull = 0.0
        for j in range(looks[name]):
            a, b, picture = readings(eye, field, sites, 1, rng)
            normal, pull = normal + a, pull + b
            if j == 0:
                first[name] = picture
                alone = map_of(normal, pull)[0]
            if j == looks["area"] - 1:
                few = map_of(normal, pull)[0]
        out[name] = alone, map_of(normal, pull)[0]
        mean, cov = guess()
        low = CONFIG["low"]
        # as many looks as the area mapper gets, and a first guess that is too low
        out[f"{name}_same"] = few, map_of(normal, pull, (low * mean, low**2 * cov))[0]
    if k:
        return truth, out
    speed, ok, read = seen[0]
    show = dict(
        leaks=dict(
            at=field["at"].round(1).tolist(), rate=(field["rate"] * 1e3).round().tolist(),
            found=ok.tolist(), read=(read * 1e3).round().tolist(), wind=float(speed),
        ),
        truth=truth.tolist(), small=float(field["small"].sum()),
        pictures={
            n: dict(
                gas=g.tolist(), seen=y.tolist(), rows=EYES[n].shape[0],
                columns=EYES[n].shape[1], wind=float(w[0]), toward=float(w[1]),
            )
            for n, (g, y, w) in first.items()
        },
        maps={n: [m.tolist() for m in v] for n, v in out.items()},
    )  # fmt: skip
    return truth, out, show


def miss(guess, truth, by):
    """The typical error of a block, over the mean of a block."""
    a, b = up(guess, by), up(truth, by)
    return float(np.sqrt(((a - b) ** 2).mean()) / b.mean())


def by_size():
    """How much of the gas each view knows leak by leak, by the size of the leak."""
    rng = np.random.default_rng([CONFIG["seed"], 1])
    sites, gas = read_sites()
    fields = [make_field(sites, gas, rng) for _ in range(CONFIG["fields"])]
    rate = np.concatenate([f["rate"] for f in fields])
    small = np.mean([f["small"].sum() for f in fields])
    mean = rate.sum() / len(fields)
    edges = np.array(CONFIG["sizes"]) / 1e3
    k = np.digitize(rate, edges) - 1
    seen = np.mean([chance(rate, s) for s in np.abs(afternoons())], 0)
    return dict(
        edges=list(CONFIG["sizes"]),
        gas=(np.bincount(k, rate, len(edges)) / len(fields)).tolist(),
        found=(np.bincount(k, rate * seen, len(edges)) / len(fields)).tolist(),
        small=float(small), large=float(mean),
        named=float(rate[rate >= CONFIG["named"] / 1e3].sum() / len(fields)),
    )  # fmt: skip


def main():
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        rows = list(pool.map(one, range(CONFIG["fields"])))
    truth = np.stack([r[0] for r in rows])
    table = {}
    for name in rows[0][1]:
        for j, word in enumerate(
            ("few", "low") if "same" in name else ("look", "many")
        ):
            got = np.stack([r[1][name][j] for r in rows])
            table[f"{name.removesuffix('_same')}_{word}"] = dict(
                errors=[miss(got, truth, b) for b in BLOCKS],
                whole=float(np.sqrt(((got.sum(1) / truth.sum(1) - 1) ** 2).mean())),
                share=np.quantile(got.sum(1) / truth.sum(1), SPAN).tolist(),
                alike=[
                    float(np.corrcoef(up(got, b).ravel(), up(truth, b).ravel())[0, 1])
                    for b in BLOCKS
                ],
            )
    flat = np.broadcast_to(truth.mean(), truth.shape)
    out = dict(
        box=dict(size=SIZE.tolist(), sites=len(read_sites()[0])),
        real=real(), made=rows[0][2],
        blocks=(np.array(BLOCKS) * SIZE[1] / ROWS).tolist(), views=table,
        flat=dict(
            errors=[miss(flat, truth, b) for b in BLOCKS],
            whole=float(np.std(truth.sum(1)) / truth.sum(1).mean()),
        ),
        truth=np.quantile(truth.sum(1), SPAN).tolist(),
        flat_low=[miss(CONFIG["low"] * flat, truth, b) for b in BLOCKS],
        start=float(guess()[0].sum()), fields=CONFIG["fields"], looks=CONFIG["looks"], sizes=by_size(),
    )  # fmt: skip
    (HERE / "fits/views.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
