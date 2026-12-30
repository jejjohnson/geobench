"""The figures of tutorial 20.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-permian-looks/dvc.yaml:draw_overpasses
"""

import json

from looks import HERE

from geobench.tutorials.pages import write_page

REPORTS = HERE.parent
BENCH = "permian-overpasses-and-clouds"
FIGURES = {
    "year": "A year of flights, and the events that they catch",
    "lengths": "The share seen, by how long an event lasts",
    "corrected": "A made year, counted and corrected",
    "fewer": "The same sources with fewer looks",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/schedule.json").read_text())
    data = {k: fit[k] for k in ("lengths", "coverage", "no_clouds", "made", "left")}
    data["flights"] = {k: fit["flights"][k] for k in fit["coverage"]}
    print(
        write_page(
            HERE,
            "overpasses",
            "xev_overpasses.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "shared.js", HERE / "overpasses.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
            },
        )
    )
