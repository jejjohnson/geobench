"""The figures of the page on the kernel classifier.

    pixi run dvc repro reports/kern-cloud-or-sea/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/sky.mjs`.
"""

import json
import sys

import numpy as np
from sky import HERE, pixels

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG = read_settings(__file__)


FIGURES = {
    "scene": "A piece of the Atlantic, seen by GOES-16",
    "steps": "Three scores on one column",
    "pull": "What a very cold cloud does to the line",
    "plane": "Three classes in two columns",
    "mixup": "What is taken for what",
    "sure": "The lead of the winner",
}
FEW, PER_DAY = CONFIG["few"], CONFIG["per_day"]


if __name__ == "__main__":
    said = json.loads((HERE / "fits/sky.json").read_text())
    d = pixels()
    rng = np.random.default_rng(CONFIG["seed"])
    few = np.sort(rng.permutation(len(d["y"]))[:FEW])
    with np.load(HERE / "fits/guesses.npz") as g:
        known = np.flatnonzero(g["known"])
        maps = {
            k: pack(g[k].ravel(), np.int8)
            for k in ("line_squares", "bell_hinge", "mask")
        }
        maps["warm"] = pack(np.clip(g["warm"], -80, 40).ravel(), np.int8)
        wide = g["warm"].shape[1]
    # the pixels that the page's code learns from, and some more of each day to test it
    others = np.setdiff1d(np.arange(len(d["y"])), known)
    test = np.sort(
        np.concatenate(
            [
                rng.permutation(others[d["day"][others] == t])[:PER_DAY]
                for t in range(12)
            ]
        )
    )
    rows = np.r_[known, test]
    write(
        HERE,
        "sky",
        FIGURES,
        dict(
            maps=maps,
            wide=wide,
            shown=said["shown"],
            N=said["N"],
            kinds=said["kinds"],
            ways=said["ways"],
            sure=said["sure"],
            mask=said["mask"],
            map=said["map"],
            few=dict(
                x=d["X"][few, 0].round(2).tolist(),
                t=d["X"][few, 4].round(3).tolist(),
                y=d["y"][few].tolist(),
            ),
            x=[pack(np.round(100 * c)) for c in d["X"][rows].T],
            y=pack(d["y"][rows], np.int8),
            day=pack(d["day"][rows], np.int8),
        ),
    )
