"""The figures of the page on the distance hidden in a kernel.

    pixi run dvc repro reports/kern-hidden-distance/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/hidden.mjs`.
"""

import json
import sys

import numpy as np
from hidden import HERE, maps


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


FIGURES = {
    "curves": "The distance hidden in a kernel",
    "cloud": "How different two places are",
    "unfold": "A map made only from distances",
    "tested": "May this distance go into a kernel?",
}


if __name__ == "__main__":
    said = json.loads((HERE / "fits/hidden.json").read_text())
    pairs, places = said["pairs"], np.array(said["places"])
    step = np.abs(places[:, None] - places[None]).sum(-1)
    ocean = np.array(said["ocean"])
    links = [
        [int(a), int(b)]
        for a, b in np.argwhere(np.isclose(step, 1.5))
        if a < b and ocean[a] == ocean[b]
    ]
    cells, _, which, _ = maps()
    flat = np.deg2rad(cells) * 6371 * [np.cos(np.deg2rad(9)), 1]
    data = dict(
        pairs=dict(
            km=pack(pairs["km"]),
            half=pack(1000 * np.array(pairs["half"])),
            same=pack(pairs["same"]),
        ),
        bins={k: np.round(v, 4).tolist() for k, v in said["bins"].items()},
        maps=dict(
            warm=dict(
                **{"from": places.tolist(), "to": np.round(said["map"], 3).tolist()},
                ocean=ocean.tolist(),
                links=links,
            ),
            sea=dict(
                **{
                    "from": np.round(flat).astype(int).tolist(),
                    "to": np.round(said["repair"]["unfolded"]).astype(int).tolist(),
                },
                ocean=which.tolist(),
                links=[],
            ),
        ),
        lengths=np.round(said["lengths"]).tolist(),
        tested={
            k: {m: np.round(t["lowest"], 6).tolist() for m, t in v.items()}
            for k, v in said["tested"].items()
        },
    )
    write(HERE, "hidden", FIGURES, data)
