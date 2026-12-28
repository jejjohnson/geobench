"""The figures of page 9.2, in one module: `pixi run dvc repro reports/kern-next-tide/dvc.yaml:draw`."""

import json
import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit.py")
A_DAY = 24 // read_settings(HERE / "fetch_data.py")["every"]  # readings
FIGURES = dict(
    ahead="Two weeks that nobody has seen",
    spectrum="The frequencies in the record, and the learned ones",
    needle="The error along one frequency",
    windows="Six stretches of the year",
)
WAYS = ("bell", "start", "weights", "all", "short", "known")
SHOWN = ("bell", "all", "known")


def data():
    said = json.loads((HERE / "fits/fit.json").read_text())
    with np.load(HERE / "data/tide.npz") as f:
        height = f["height"]
    jobs, first = said["jobs"], said["jobs"][0]["first"]
    full = max(g["bumps"] for g in jobs if g["way"] == "short")
    pick = lambda way: [
        g for g in jobs if g["way"] == way and (way == "bell" or g["bumps"] == full)
    ]
    learned = height[first * A_DAY : (first + FIT["learn"]) * A_DAY]
    record = height[first * A_DAY : (first + FIT["learn"] + FIT["test"]) * A_DAY]
    best = np.array(pick("all")[0]["dials"])
    f, size = (np.array(said["spectrum"][k]) for k in ("frequency", "size"))
    short = lambda v, digits=4: np.round(v, digits).tolist()
    return dict(
        day=A_DAY,
        learn=FIT["learn"],
        test=FIT["test"],
        height=pack(record, scale=1000),
        mean=float(learned.mean()),
        shown=CONFIG["shown"],
        guesses={way: pack(pick(way)[0]["guess"], scale=1000) for way in SHOWN},
        spectrum=dict(step=float(f[1]), size=short(size)),
        bumps=[
            short(v)
            for v in zip(
                best[full : 2 * full],
                np.exp(best[:full]),
                np.exp(best[2 * full : 3 * full]),
                strict=True,
            )
        ],
        starts=short(said["peaks"][0]),
        tides={k: round(v, 5) for k, v in said["tides"].items()},
        needle=dict(
            frequency=short(said["needle"]["frequency"]),
            error=short(said["needle"]["error"]),
        ),
        errors={way: [short(g["parts"], 3) for g in pick(way)] for way in WAYS},
        windows=[g["first"] for g in pick("all")],
    )


if __name__ == "__main__":
    write(HERE, "tides", FIGURES, data())
