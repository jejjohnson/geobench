"""The figures of tutorial 5.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-valencia-peaks/dvc.yaml:draw_gpd
"""

import json

import numpy as np
from figures import draw, record
from peaks import HERE

from geobench.tutorials.figures import rounded


FIGURES = {
    "record": "By how much does each storm pass the line?",
    "hand": "Two numbers, by hand",
    "raise": "Raise the line, and the law moves with it",
    "parents": "Cut any law high enough",
    "straight": "Every storm where the law puts it",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/gpd.json").read_text())
    parents = fit["parents"]
    draw(
        "gpd",
        "xev_gpd.md",
        "valencia-excess",
        FIGURES,
        dict(
            record=record(),
            place=np.array(fit["place"]).tolist(),
            best=rounded(fit["best"], 4),
            draws={k: rounded(v, 3) for k, v in fit["draws"].items()},
            parents=dict(
                at=rounded(parents["at"], 2),
                laws={
                    k: dict(
                        limit=v["limit"],
                        rows=[
                            dict(
                                share=r["share"],
                                shape=round(r["shape"], 4),
                                scale=round(r["scale"], 4),
                                passed=rounded(r["passed"], 6),
                            )
                            for r in v["rows"]
                        ],
                    )
                    for k, v in parents["laws"].items()
                },
            ),
            straight={
                k: [rounded(row, 1) for row in v]
                if k.endswith("ends")
                else rounded(v, 1)
                for k, v in fit["straight"].items()
            },
        ),
    )
