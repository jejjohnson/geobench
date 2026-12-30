"""The settings of the two maps, by the evidence of pieces of April's maps, and what the maps miss, from April's buoys.

pixi run dvc repro reports/gp-lost-raft/dvc.yaml:settings
"""

import json

import numpy as np
from model import HERE, Field, Maps, km, tracks
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def best(maps, what):
    pieces = [
        maps.cells(what, day, place, (0, 0))
        for day in CONFIG["days"]
        for place in CONFIG["places"]
    ]
    loss = lambda q: -sum(Field(x, y, *np.exp(q)).evidence for x, y in pieces) / 1e3
    found = minimize(
        loss,
        np.log(CONFIG["start"][what]),
        method="Nelder-Mead",
        options=dict(xatol=1e-2, fatol=1e-3),
    )
    return np.exp(found.x).tolist()


def missed(maps, seen, current, water):
    """What is left of a day's way after the map's current, and of a buoy's temperature after the map's."""
    ways, warm = {}, []
    for (name, day), here in [*seen.items()][:: CONFIG["every"]]:
        for d in (day, day + 1):
            here, there = seen.get((name, d)), seen.get((name, d + 1))
            if here is None or there is None or d + 1 > CONFIG["until"]:
                continue
            fields = [
                Field(*maps.cells("current", e, here, (0, 0)), *current)
                for e in (d, d + 1)
            ]
            half = 0.5 * fields[0].at(np.zeros((1, 2)))[0][0]
            ways[name, d] = (
                km(there, here) - half - 0.5 * fields[1].at(half[None])[0][0]
            )
        here = seen[name, day]
        if day <= CONFIG["until"] and np.isfinite(here[2]):
            x, y = maps.cells("water", day, here, (0, 0))
            warm.append(here[2] - Field(x, y, *water).at(np.zeros((1, 2)))[0][0, 0])
    return ways, np.array(warm)


if __name__ == "__main__":
    maps, seen = Maps(), tracks()
    said = {what: best(maps, what) for what in ("current", "water")}
    ways, warm = missed(maps, seen, said["current"], said["water"])
    r = np.array(list(ways.values()))
    pairs = np.array(
        [(w, ways[n, d + 1]) for (n, d), w in ways.items() if (n, d + 1) in ways]
    )
    said |= dict(
        missed=float(np.sqrt((r**2).mean())),
        memory=float((pairs[:, 0] * pairs[:, 1]).sum() / np.sqrt((pairs[:, 0] ** 2).sum() * (pairs[:, 1] ** 2).sum())),
        offset=float(np.median(warm)),
        reading=float(np.sqrt(np.mean((warm - np.median(warm)) ** 2))),
        days=len(r), readings=len(warm),
    )  # fmt: skip
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/settings.json").write_text(json.dumps(said, indent=1))
    print(said)
    print(
        "quantiles of the temperature left",
        np.quantile(warm, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(2),
    )
