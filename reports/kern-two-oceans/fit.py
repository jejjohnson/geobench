"""Which distance fills the gaps best on both sides of Panama? Writes `fits/panama.json`.

pixi run dvc repro reports/kern-two-oceans/dvc.yaml:fit
"""

import json

import numpy as np
from oceans import (
    FAR,
    HERE,
    LENGTHS,
    by_sea,
    distances,
    fit,
    flat,
    great_circle,
    maps,
    network,
)
from scipy.sparse.csgraph import dijkstra

from geobench.tutorials.kernels import matern
from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


COUNTS, DRAWS, CLOSE = (
    CONFIG["counts"],
    CONFIG["draws"],
    CONFIG["close"],
)  # readings, random sets of places, and "close to the other ocean" in km
YEAR = 7  # 2018, the map of the figures
COLON, PANAMA_CITY = (
    CONFIG["colon"],
    CONFIG["panama_city"],
)  # the sea cells in front of the two cities


def around_south_america():
    """Kilometres by sea from the Caribbean side to the Pacific side without the canal, on the world map of 2 degrees."""
    with np.load(HERE.parent / "kern-world-map/data/december.npz") as d:
        wet, latitude, longitude = (
            np.isfinite(d["warmer"]).all(0),
            d["latitude"],
            d["longitude"],
        )
    for lat, lon in (
        (10, 276),
        (8, 276),
        (8, 278),
        (8, 280),
        (8, 282),
    ):  # the land bridge is too narrow for this map
        wet[(lat + 88) // 2, lon // 2] = False
    j, i = np.nonzero(wet)
    a, b = (
        int(np.flatnonzero((latitude[j] == lat) & (longitude[i] == 280))[0])
        for lat in (10, 6)
    )
    return float(
        dijkstra(
            network(wet, latitude, longitude, round_the_globe=True),
            directed=False,
            indices=a,
        )[b]
    )


def compare(n, rng):
    """The error of each distance over DRAWS random sets of `n` places, at the cells that were not read: all, and close to the other ocean."""
    places, sea, ocean, _ = maps()
    runs = {k: [] for k in ("round", "apart", "sea")}
    for _ in range(DRAWS):
        readings = rng.choice(len(places), n, replace=False)
        d = distances(readings)
        unread = ~np.isin(np.arange(len(places)), readings)
        close = (
            np.where(ocean[:, None] != ocean[readings][None], d["round"], np.inf).min(1)
            < CLOSE
        )
        near, away = close & unread, ~close & unread
        for name, km in d.items():
            guess, length, _ = fit(km, readings, sea)
            e = (guess - sea) ** 2
            runs[name].append(
                (
                    e[:, unread].mean(),
                    e[:, near].mean(),
                    e[:, away].mean(),
                    length,
                    near.sum(),
                    np.linalg.eigvalsh(matern(km[readings], length))[0],
                    min(
                        np.linalg.eigvalsh(matern(km[readings], v))[0] for v in LENGTHS
                    ),
                )
            )
    said = {}
    for name, r in runs.items():
        r = np.array(r)
        everywhere, near, elsewhere = np.sqrt(r[:, :3].mean(0)).tolist()
        said[name] = dict(
            everywhere=everywhere,
            close=near,
            elsewhere=elsewhere,
            length=float(np.median(r[:, 3])),
            cells=float(r[:, 4].mean()),
            lowest=float(r[:, 5].min()),
            worst=float(r[:, 6].min()),
            draws=np.sqrt(r[:, :2]).tolist(),
        )
    return said


if __name__ == "__main__":
    places, sea, ocean, _ = maps()
    a, b = (int(np.flatnonzero((places == p).all(1))[0]) for p in (COLON, PANAMA_CITY))
    two = places[[a]], places[[b]]
    said = dict(
        cells=len(places),
        spread=rms(sea - sea.mean(1, keepdims=True)),
        canal=float(great_circle(*two)[0, 0]),
        canal_flat=float(flat(*two, 9)[0, 0]),
        around=around_south_america(),
        across=[sea[:, a].tolist(), sea[:, b].tolist()],
    )
    assert by_sea([a])[b, 0] == FAR
    rng = np.random.default_rng(CONFIG["seed"])
    said["first"] = sorted(
        rng.choice(len(places), COUNTS[0], replace=False).tolist()
    )  # the readings of the figures
    said["runs"] = {str(n): compare(n, rng) for n in COUNTS}
    # by sea, the matrix of all cells has negative eigenvalues at the length that the figures use
    length = fit(by_sea(said["first"]), said["first"], sea)[1]
    said["all_cells"] = dict(
        length=length,
        lowest=float(
            np.linalg.eigvalsh(matern(by_sea(np.arange(len(places))), length))[0]
        ),
    )
    said["guesses"] = {}
    for name, km in distances(said["first"]).items():
        guess, length, noise = fit(km, said["first"], sea)
        said["guesses"][name] = dict(
            length=length,
            noise=noise,
            error=rms(np.delete((guess - sea)[YEAR], said["first"])),
            guess=guess[YEAR].tolist(),
        )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/panama.json").write_text(json.dumps(said))
    print(
        {
            k: v
            for k, v in said.items()
            if k not in ("runs", "guesses", "first", "across")
        }
    )
    for n, one in said["runs"].items():
        for name, r in one.items():
            print(
                n,
                name,
                {k: v for k, v in r.items() if k != "draws"},
                "better near the bridge in",
                sum(
                    a[1] < b[1]
                    for a, b in zip(r["draws"], one["round"]["draws"], strict=True)
                ),
            )
    print(
        {k: (v["length"], v["noise"], v["error"]) for k, v in said["guesses"].items()}
    )
