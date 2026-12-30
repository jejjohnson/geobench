"""The distance hidden in the sea, and which distances give a kernel. Writes `fits/hidden.json`.

pixi run dvc repro reports/kern-hidden-distance/dvc.yaml:fit
"""

import json

import numpy as np
from hidden import HERE, coordinates, departures, maps, squared, straight, turned
from oceans import EARTH, FAR, by_sea, fit, great_circle

from geobench.tutorials.globe import on_globe
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BINS = np.arange(*CONFIG["bins"])  # km
LENGTHS = np.geomspace(*CONFIG["lengths"])  # km
N, COUNTS, DRAWS, CLOSE, KEEP = (
    CONFIG["n"],
    CONFIG["counts"],
    CONFIG["draws"],
    CONFIG["close"],
    CONFIG["keep"],
)


def in_space(places):
    lon, lat = places.T
    return on_globe(lat, lon, EARTH)


def tested(d):
    """Can this table of distances go into a bell or into an exponential, for every length?"""
    out = {}
    for name, D2, k in (
        ("bell", d**2, lambda v: np.exp(-0.5 * v**2)),
        ("exponential", d, lambda v: np.exp(-v)),
    ):
        values, _ = coordinates(D2)
        lowest = [float(np.linalg.eigvalsh(k(d / length))[0]) for length in LENGTHS]
        out[name] = dict(
            negative=float(-values[values < 0].sum() / np.abs(values).sum()),
            lowest=lowest,
        )
    return out


def world(n, rng):
    """Places spread evenly over the whole sea, from the world map of page 3.1."""
    with np.load(HERE.parent / "kern-world-map/data/december.npz") as d:
        j, i = np.nonzero(np.isfinite(d["warmer"]).all(0))
        places = np.c_[d["longitude"][i], d["latitude"][j]].astype(float)
    area = np.cos(np.deg2rad(places[:, 1]))
    return places[rng.choice(len(places), n, replace=False, p=area / area.sum())]


def repaired(keep):
    """The way by sea as a straight distance between `keep` new coordinates for each cell, one ocean at a time."""
    places, _, ocean, _ = maps()
    d, said, unfolded = np.full((len(places),) * 2, FAR), {}, np.zeros_like(places)
    for o, name in enumerate(("Pacific", "Caribbean")):
        cells = np.flatnonzero(ocean == o)
        way = by_sea(cells)[cells]
        X = coordinates(way**2)[1][:, :keep]
        new = straight(X)
        flat = np.deg2rad(places[cells]) * EARTH * [np.cos(np.deg2rad(9)), 1]
        unfolded[cells] = turned(X[:, :2], flat, stretch=False)
        d[np.ix_(cells, cells)] = new
        pairs = np.triu_indices(len(cells), 1)
        said[name] = dict(
            mean=float(way[pairs].mean()),
            off=float(np.sqrt(np.mean((new - way)[pairs] ** 2))),
        )
    return d, said | dict(unfolded=unfolded.tolist())


if __name__ == "__main__":
    # 1. the distance hidden in the sea
    places, ocean, warmer, size = departures()
    D2 = squared(warmer.T @ warmer / len(warmer))
    assert np.allclose(D2, ((warmer[:, :, None] - warmer[:, None]) ** 2).mean(0))
    km, (a, b) = great_circle(places, places), np.triu_indices(len(places), 1)
    same = ocean[a] == ocean[b]
    values, X = coordinates(D2)
    said = dict(
        dates=len(warmer),
        places=places.tolist(),
        ocean=ocean.tolist(),
        size=size.tolist(),
    )
    said["pairs"] = dict(
        km=km[a, b].tolist(),
        half=(D2[a, b] / 2).tolist(),
        same=same.astype(int).tolist(),
    )
    said["bins"] = {
        name: [
            [float((km[a, b][q]).mean()), float((D2[a, b][q] / 2).mean()), int(q.sum())]
            for lo in BINS
            if (q := which & (km[a, b] >= lo) & (km[a, b] < lo + 200)).any()
        ]
        for name, which in (("same", same), ("other", ~same))
    }
    said["share"], said["map"] = (
        (values / values.sum())[:6].tolist(),
        turned(X[:, :2], places).tolist(),
    )
    across = np.sqrt(D2)
    middle = [
        across[np.ix_(ocean == i, ocean == j)] for i, j in ((0, 0), (1, 1), (0, 1))
    ]
    said["typical"] = [float(np.median(m[m > 0])) for m in middle]
    # 2. which distances give a kernel
    rng = np.random.default_rng(CONFIG["seed_main"])
    cells, _, which, _ = maps()
    some = rng.choice(np.flatnonzero(which == 0), N, replace=False)
    here, globe = cells[some], world(N, rng)
    flat = np.deg2rad(here) * EARTH * [np.cos(np.deg2rad(8)), 1]
    tables = dict(
        flat=straight(flat),
        block=np.abs(flat[:, None] - flat[None]).sum(-1),
        surface=great_circle(here, here),
        sea=by_sea(some)[some],
        chord=straight(in_space(globe)),
        globe=great_circle(globe, globe),
    )
    said["lengths"], said["tested"] = (
        LENGTHS.tolist(),
        {k: tested(d) for k, d in tables.items()},
    )
    # 3. a repaired way by sea, on the maps of the last page
    tables = {str(keep): repaired(keep) for keep in KEEP}
    d, said["repair"] = tables["2"]
    said["off"] = {
        k: [t[1][o]["off"] for o in ("Pacific", "Caribbean")] for k, t in tables.items()
    }
    _, sea, _, _ = maps()
    rng, said["errors"] = (
        np.random.default_rng(CONFIG["seed_main_2"]),
        {},
    )  # not the places of the last page
    straight_ = great_circle(cells, cells)
    for n in COUNTS:
        runs = {
            k: [] for k in ("by sea", *tables)
        }  # mean squared error of each draw: everywhere, close to the other ocean
        for _ in range(DRAWS):
            seen = rng.choice(len(cells), n, replace=False)
            near = (
                np.where(
                    which[:, None] != which[seen][None], straight_[:, seen], np.inf
                ).min(1)
                < CLOSE
            )
            near[seen] = False
            for name in runs:
                table = by_sea(seen) if name == "by sea" else tables[name][0][:, seen]
                e = (fit(table, seen, sea)[0] - sea) ** 2
                runs[name].append((np.delete(e, seen, 1).mean(), e[:, near].mean()))
        said["errors"][str(n)] = {k: np.array(v).tolist() for k, v in runs.items()}
    said["repaired_lowest"] = float(
        np.linalg.eigvalsh(
            (1 + np.sqrt(3) * d / 191.7) * np.exp(-np.sqrt(3) * d / 191.7)
        )[0]
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/hidden.json").write_text(json.dumps(said))
    print(
        {
            k: said[k]
            for k in ("dates", "bins", "share", "typical", "off", "repaired_lowest")
        }
    )
    print(
        "sizes",
        [float(np.median(size[ocean == o]).round(2)) for o in (0, 1)],
        size.min().round(2),
        size.max().round(2),
    )
    for n, runs in said["errors"].items():
        better = np.array(runs["2"])[:, 1] < np.array(runs["by sea"])[:, 1]
        print(
            n,
            {k: np.sqrt(np.mean(v, 0)).round(3).tolist() for k, v in runs.items()},
            "better close by in",
            better.sum(),
        )
    print({k: v for k, v in said["repair"].items() if k != "unfolded"})
    for k, v in said["tested"].items():
        print(
            k,
            {
                m: (round(t["negative"], 4), round(min(t["lowest"]), 4))
                for m, t in v.items()
            },
        )
