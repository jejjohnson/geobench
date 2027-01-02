"""Two cuts of the orbits in `raw/year/`, which `fetch_year.py` downloads. Not a stage,
since the 11 GB of the orbits are not stored: `finds` writes every field of a tile around
each find of the network (`data/finds.npz`), and `places` the methane and the wind around
the places of tutorial 34.3 on each day of the year (`data/places.npz`)."""

import concurrent.futures as futures
import sys

import numpy as np
from orbits import CONFIG as ORBITS, HERE, good, put, without_stripes

from geobench.tutorials.globe import local_map
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIELDS = dict(
    albedo="albedo",
    aerosol="aerosol",
    pressure="pressure",
    misfit="chi2",
    east="u",
    north="v",
    latitude="lat",
    longitude="lon",
    carbon="co",
    surface="surface",
)
USED = ("row", "col", "qa", "surface", "lat", "lon", "x", "albedo", "height", "u", "v")


def around(job):
    """The fields of one orbit in tiles with each of its finds near the middle."""
    orbit, spots = job
    d = dict(np.load(HERE / f"raw/year/{orbit:05d}.npz"))
    side, size = ORBITS["tile"]["side"], tuple(d["shape"])
    first = np.clip(spots - side // 2, 0, np.array(size) - side)
    step = np.arange(side)
    cut = lambda a: a[first[:, :1, None] + step[:, None], first[:, 1:, None] + step]
    out = {k: cut(put(d, v)) for k, v in FIELDS.items()}
    return out | dict(gas=cut(without_stripes(put(d, "x"))), first=first)


def finds():
    found = np.load(HERE / "fits/finds.npz")
    order = np.argsort(found["orbit"], kind="stable")
    orbits, begin = np.unique(found["orbit"][order], return_index=True)
    jobs = [
        (int(o), found["spot"][order[k]])
        for o, k in zip(orbits, np.split(np.arange(len(order)), begin[1:]), strict=True)
    ]
    with futures.ProcessPoolExecutor(CONFIG["workers"]) as pool:
        cuts = list(pool.map(around, jobs, chunksize=8))
    out = {k: np.concatenate([c[k] for c in cuts]) for k in cuts[0]}
    out = {
        k: v if k in ("first", "latitude", "longitude", "gas") else v.astype("f2")
        for k, v in out.items()
    }
    # methane to a twentieth of a ppb, and places to a few metres
    out["gas"] = np.round(out["gas"] * 20) / 20
    np.savez_compressed(HERE / "data/finds.npz", **out, order=order)
    print({k: v.shape for k, v in out.items()})


def near(job):
    """The readings of one orbit around each of the places: km to the east and north,
    ppb, and the wind and the brightness of the ground there."""
    path, places = job
    d, out, far = np.load(path), [], CONFIG["far"]
    lat, lon = d["lat"], d["lon"]
    close = [
        (k, p)
        for k, p in enumerate(places)
        if (
            (np.abs(lat - p[0]) < 2) & (np.abs((lon - p[1] + 180) % 360 - 180) < 3)
        ).any()
    ]
    if not close:
        return out
    d = {k: d[k] for k in (*USED, "start", "shape")}
    ok = good(d)
    lat, lon = lat[ok], lon[ok]
    gas = without_stripes(put(d, "x"))[
        d["row"][ok].astype(int), d["col"][ok].astype(int)
    ]
    for k, place in close:
        x = local_map(lat, lon, place)
        here = np.hypot(*x.T) < far
        if here.sum() < CONFIG["least"]:
            continue
        rows = dict(
            place=np.full(here.sum(), k, "u1"),
            x=np.round(x[here] * 100).astype("i2"),
            gas=np.round((gas[here] - 1500) * 20).astype("u2"),
            albedo=np.round(d["albedo"][ok][here] * 250).clip(0, 255).astype("u1"),
            height=d["height"][ok][here].astype("i2"),
            east=np.round(d["u"][ok][here] * 1000).astype("i2"),
            north=np.round(d["v"][ok][here] * 1000).astype("i2"),
        )
        out.append((int(path.stem), str(d["start"])[:10], rows))
    return out


def places(table):
    """`table` holds latitude and longitude, a row each."""
    jobs = [(p, table) for p in sorted((HERE / "raw/year").glob("*.npz"))]
    with futures.ProcessPoolExecutor(CONFIG["workers"]) as pool:
        looks = [q for r in pool.map(near, jobs, chunksize=16) for q in r]
    rows = {k: np.concatenate([q[2][k] for q in looks]) for k in looks[0][2]}
    np.savez_compressed(
        HERE / "data/places.npz",
        table=table,
        orbit=[q[0] for q in looks],
        day=[q[1] for q in looks],
        ends=np.cumsum([len(q[2]["gas"]) for q in looks]),
        **rows,
    )
    print(len(looks), len(rows["gas"]))


if __name__ == "__main__":
    if "finds" in sys.argv:
        finds()
    if "places" in sys.argv:
        t = np.genfromtxt(
            HERE / "data/places.csv",
            delimiter=",",
            names=True,
            dtype=None,
            encoding=None,
        )
        places(np.stack([t["latitude"], t["longitude"]], 1))
