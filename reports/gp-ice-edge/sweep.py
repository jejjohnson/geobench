"""Models on the maps of ten years. `kinds`: every kind of layer and the rivals. `numbers`: more or fewer readings,
weights, layers and hidden numbers.

    pixi run dvc repro reports/gp-ice-edge/dvc.yaml:kinds reports/gp-ice-edge/dvc.yaml:numbers
"""

import json
import sys

from model import HERE, one

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
USUAL = CONFIG["usual"]


def kinds():
    return [
        (name, USUAL, {})
        for name in ("smooth", "squashed", "p", "w", "pp", "pw", "wp", "ww")
    ]


def numbers():
    asked = [
        (name, many, {})
        for many in CONFIG["counts"]
        if many != USUAL
        for name in ("smooth", "squashed", "pp")
    ]
    asked += [
        (name, USUAL, dict(weights=weights))
        for weights in CONFIG["weights"]
        for name in ("pp", "wp")
    ]
    asked += [("p" * depth, USUAL, {}) for depth in CONFIG["depths"]]
    asked += [
        ("p" * depth, USUAL, dict(linear=False)) for depth in (2, max(CONFIG["depths"]))
    ]
    return [*asked, ("pp", USUAL, dict(width=2))]


if __name__ == "__main__":
    part = sys.argv[1]
    asked = dict(kinds=kinds, numbers=numbers)[part]()
    rows = run_jobs(
        one,
        [
            (name, day, many, more)
            for name, many, more in asked
            for day in CONFIG["days"]
        ],
        cores=4,
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{part}.json").write_text(json.dumps(rows, indent=1))
