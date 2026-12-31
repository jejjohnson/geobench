"""The figures of the page on what looks unusual.

    pixi run dvc repro reports/kern-lost-salt/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/salt.mjs`.
"""

import json
import sys

import numpy as np
from salt import HERE


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


FIGURES = {
    "samples": "What the floats sent",
    "fence": "A boundary around good samples",
    "rules": "Four rules, and what they flag",
    "curve": "Rejected samples found, and false alarms",
}


if __name__ == "__main__":
    said = json.loads((HERE / "fits/salt.json").read_text())
    shown = said["shown"]
    pairs = {}
    for name in ("learn", "good", "bad"):
        X = np.array(shown[name])
        pairs[name] = dict(salt=pack(1000 * (X[:, 0] - 34)), warm=pack(1000 * X[:, 1]))
    data = dict(
        pairs=pairs, mean=shown["mean"], sd=shown["sd"], maps={k: pack(v, np.int8) for k, v in shown["maps"].items()}, salt=shown["salt"], warm=shown["warm"],
        caught=shown["caught"], lengths=shown["lengths"], at=said["curve"],
        curves={o: {k: np.mean([d["curve"][k] for d in draws], 0).round(4).tolist() for k in draws[0]["curve"]} for o, draws in said["oceans"].items()},
    )  # fmt: skip
    write(HERE, "salt", FIGURES, data)
