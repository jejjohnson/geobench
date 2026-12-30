"""The figures of tutorial 20.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-permian-looks/dvc.yaml:draw_detection
"""

import json

import numpy as np
from looks import CONFIG as LOOKS
from looks import HERE

from geobench.tutorials.figures import rounded
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings

FITTED = read_settings(HERE / "fit_pairs.py")
REPORTS = HERE.parent
BENCH = "permian-which-leaks-are-seen"
FIGURES = {
    "pairs": "Does the other look see it too?",
    "line_of_sight": "The chance that a look sees a leak",
    "thinned": "The leaks of an hour of flight",
    "puzzle": "What hiding explains of the plumes in strong wind",
}


def groups(found, edges):
    """The bars of one way of grouping, with their names."""
    names = [f"up to {edges[0]:g}", *(f"{a:g}–{b:g}" for a, b in zip(edges, edges[1:]))]
    return [
        dict(g, name=n)
        for g, n in zip(found, [*names, f"above {edges[-1]:g}"], strict=True)
    ]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/pairs.json").read_text())
    before = json.loads(
        (HERE.parent / "xev-permian-marks/fits/moving_marks.json").read_text()
    )["seen"]
    twice = float(np.log(FITTED["winds"][-1] / FITTED["winds"][0]))
    line = {k: v[1] for k, v in fit["line"].items()}
    law = fit["seen"]["hiding"]["law"]
    record, hiding, old = fit["record"], fit["seen"]["hiding"], fit["before"]

    def rows(seen, now, then=None):
        found = [
            ("The record", "ink", seen),
            ("Hiding, with the line of 19.2", "f1", then),
        ]
        found += [("Hiding, with the line of the pairs", "f4", now)]
        return [
            None if v is None else dict(name=n, colour=c, v=rounded(v, 4))
            for n, c, v in found
        ]

    def fewer(v):
        return sorted(-np.log(v))

    def middle_first(v):
        return [v[1], v[0], v[2]]

    data = dict(
        reference=LOOKS["reference_wind"],
        groups=dict(
            size=groups(fit["by_size"], FITTED["groups"]),
            wind=groups(fit["by_wind"], FITTED["wind_groups"]),
        ),
        lines=[
            dict(
                half=round(h, 3),
                power=round(g, 3),
                blur=round(float(np.exp(b)), 3),
                ceiling=round(1 / (1 + float(np.exp(-c))), 4),
            )
            for h, g, b, c in fit["some_lines"]
        ],
        middle=dict(
            half=line["half"],
            power=line["power"],
            blur=float(np.exp(line["blur"])),
            ceiling=fit["ceiling"][1],
        ),
        before=dict(
            half=float(np.log(fit["before"]["half"])),
            power=1.0,
            ceiling=1.0,
            blur=float(np.exp(before["log_blur"][1])),
        ),
        law=dict(mu=law["mu"][1], sd=float(np.exp(law["spread"][1]))),
        pace=fit["leaks_an_hour"],
        puzzle=dict(
            pace=rows(
                twice * np.sort(record["pace"]),
                fewer(hiding["fewer"]),
                fewer(old["fewer"]),
            ),
            size=rows(
                twice * np.array(record["size_slope"]),
                twice * np.array(hiding["size_slope"]),
            ),
            sum=rows(
                twice * np.array(middle_first(record["sum_slope"])),
                twice * np.array(hiding["sum_slope"]),
                twice * np.array(old["sum_slope"]),
            ),
        ),
    )
    print(
        write_page(
            HERE,
            "detection",
            "xev_detection.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "shared.js", HERE / "detection.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
            },
        )
    )
