"""The figures of tutorial 11.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-forced-heat/dvc.yaml:draw_shared_ode
"""

import json

import numpy as np
from figures import grid_of_cells
from sheets import draw
from stations import records
from weigh import HERE

from geobench.tutorials.figures import rounded


FIGURES = {
    "gauges": "41 stations, one hidden curve",
    "push": "What a hot year does to all of them",
    "delay": "What 41 stations know about the delay",
    "curve": "The hidden curve",
    "moved": "Each on its own, and all together",
    "left": "What two stations still have in common",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/shared_ode.json").read_text())
    _, about = records()
    box, bare, network, line = fit["fits"]
    middle = lambda rows: rounded(np.asarray(rows)[:, 0], 2)
    draw(
        "shared_ode",
        "xev_shared_ode.md",
        "aemet-shared-ode",
        FIGURES,
        dict(
            years=fit["years"],
            maxima=[],
            records=rounded(fit["maxima"], 1),
            stations=dict(
                name=[n.title() for n in about.name],
                altitude=[round(v) for v in about.altitude],
                cell=about.cell.tolist(),
            ),
            fits=dict(
                box=dict(level=middle(box["level"]), loading=middle(box["loading"])),
            ),
            push=rounded(box["push"], 2),
            curves={
                k: rounded(f["curve"], 2)
                for k, f in dict(box=box, network=network, line=line, bare=bare).items()
            },
            rises={
                k: rounded(f["rise"], 2)
                for k, f in dict(box=box, network=network, line=line, bare=bare).items()
            },
            bars=dict(box=rounded(box["bars"], 4), bare=rounded(bare["bars"], 4)),
            delays=dict(box=rounded(box["delay"], 1), bare=rounded(bare["delay"], 1)),
            moved=dict(
                own=rounded(fit["own"]["moved"], 2), box=rounded(box["moved"], 2)
            ),
            apart=fit["apart"],
            left=dict(box=rounded(box["left"], 2), bare=rounded(bare["left"], 2)),
            map=grid_of_cells(),
        ),
    )
