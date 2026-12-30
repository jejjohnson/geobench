"""The figures of tutorial 19.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-permian-marks/dvc.yaml:draw_flow_marks
"""

import json

import numpy as np
from plumes import HERE, flights_of, windy_flights
from scipy import stats

from geobench.tutorials.figures import rounded
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


FITTED = read_settings(HERE / "fit_flow_marks.py")
STUDY = read_settings(HERE / "fit_flow_study.py")
REPORTS = HERE.parent
BENCH = "permian-plume-shapes"
FIGURES = {
    "layers": "What the layers of a flow do",
    "maps": "Three laws for the mass and the length",
    "tail": "The tail of the rates",
    "study": "How many marks a flow needs",
}


if __name__ == "__main__":
    if STUDY["sizes"][1] != 100 or STUDY["sizes"][3] != 1000:
        raise ValueError("the text of the figure `study` names 100 and 1,000 marks")
    fit = json.loads((HERE / "fits/flow_marks.json").read_text())
    study = json.loads((HERE / "fits/flow_study.json").read_text())
    autumn, _ = flights_of("2019")
    spring, _ = windy_flights()
    n, logs = len(autumn), np.log(autumn.rate)
    grid = np.array(fit["curve"]["grid"])
    ten = FITTED["above"].index(10000)
    data = dict(
        path=[rounded(np.array(p), 2) for p in fit["path"]],
        long=[int(v) for v in spring.length >= FITTED["longest"]],
        round=fit["round"],
        axes=[rounded(a, 3) for a in fit["axes"]],
        maps={k: rounded(np.exp(np.array(v)), 3) for k, v in fit["maps"].items()},
        middle=fit["middle"],
        wide=fit["wide"],
        gain={k: fit["scores"]["pair"][k]["gain"] for k in ("mixture", "flow")},
        rates=rounded(np.sort(autumn.rate)[::-1], 0),
        left={
            name: [
                [round(float(x), 3), float(f"{n * y:.3g}")]
                for x, y in zip(grid / np.log(10), up, strict=True)
            ]
            for name, up in (
                ("normal", stats.norm.sf(grid, logs.mean(), logs.std(ddof=0))),
                ("flow", fit["curve"]["left"]),
            )
        },
        beyond=dict(
            lognormal=n * fit["beyond"]["lognormal"][ten],
            flow=n * fit["beyond"]["flow"][ten],
            found=fit["found"]["2019"][ten],
        ),
        study={
            k: v if k == "sizes" else {a: rounded(b, 4) for a, b in v.items()}
            for k, v in study.items()
        },
    )
    print(
        write_page(
            HERE,
            "flow_marks",
            "xev_flow_marks.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "flow_marks.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
            },
        )
    )
