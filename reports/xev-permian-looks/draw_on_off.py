"""The figures of tutorial 20.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-permian-looks/dvc.yaml:draw_on_off
"""

import json

from looks import HERE

from geobench.tutorials.pages import write_page

REPORTS = HERE.parent
BENCH = "permian-sources-that-switch"
FIGURES = {
    "looks": "Three sources, and what the looks saw",
    "switching": "A source that switches on and off",
    "counted": "How often is a source on? Three answers",
    "gaps": "How often a source is seen again",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/on_off.json").read_text())
    study = json.loads((HERE / "fits/on_off_study.json").read_text())
    listed, found = fit["fits"]["listed"], study["found"]
    data = dict(
        shown=[{k: q[k] for k in ("days", "seen", "curve")} for q in fit["shown"]],
        fit={k: listed[k][1] for k in ("on", "spell", "pause")},
        counted=dict(
            record=[[fit["seen_per_look"]], fit["fits"]["any"]["on"], listed["on"]],
            made=[found["counted"], found["any"], found["listed"]],
        ),
        truth=study["truth"]["on"],
        again=fit["again"]["seen"],
        model=fit["again"]["model"],
    )
    print(
        write_page(
            HERE,
            "on_off",
            "xev_on_off.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "shared.js", HERE / "on_off.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
            },
        )
    )
