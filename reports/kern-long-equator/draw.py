"""The figures of page 9.1, in one module: `pixi run dvc repro reports/kern-long-equator/dvc.yaml:draw`."""

import json
import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG = read_settings(__file__)
FIGURES = dict(
    maps="The sea at 100 m, with one length and with two",
    surface="The error over two lengths, and the way down",
    race="The gradient against random guesses",
    counts="How many profiles the dials need",
)


def data():
    said = json.loads((HERE / "fits/fit.json").read_text())
    with np.load(HERE / "data/floats.npz") as f:
        d = {k: f[k] for k in f.files}
    short = lambda v, digits=3: np.round(v, digits).tolist()
    learned = np.array(said["learned"])
    dry = d["land"].ravel()
    return dict(
        shape=d["land"].shape,
        range=(CONFIG["coldest"], CONFIG["warmest"]),
        maps={
            k: pack(np.where(dry, -1, v), scale=100) for k, v in said["maps"].items()
        },
        places=dict(
            lon=pack(d["lon"][learned], scale=100),
            lat=pack(d["lat"][learned], scale=100),
            t=pack(d["temperature"][learned], scale=100),
        ),
        lengths={k: short(v[0]["lengths"][:2]) for k, v in said["sets"].items()},
        surface={k: short(v) for k, v in said["surface"].items()},
        walks=[short(w) for w in said["walks"]],
        race=dict(
            gradient=[short(v) for v in said["race"]["gradient"]],
            guesses=short(said["race"]["guesses"]),
            seconds=said["race"]["seconds"],
        ),
        counts={
            many: {k: short(np.mean(v, 0)) for k, v in sets.items()}
            for many, sets in said["counts"].items()
        },
        page=[
            {
                k: pack(d[k][rows], scale=s)
                for k, s in (("lon", 100), ("lat", 100), ("temperature", 1000))
            }
            | {
                "day": pack(d["day"][rows], scale=500),
                "number": np.unique(d["number"][rows], return_inverse=True)[1].tolist(),
            }
            for rows in map(np.array, said["page"])
        ],
    )


if __name__ == "__main__":
    write(HERE, "lengths", FIGURES, data())
