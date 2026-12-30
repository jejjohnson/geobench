"""The figures of tutorial 20.4, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-permian-looks/dvc.yaml:draw_panel_filter
"""

import json

from looks import HERE, all_looks

from geobench.tutorials.pages import write_page

REPORTS = HERE.parent
BENCH = "permian-many-sources"
FIGURES = {
    "table": "The table that the filter runs over",
    "kinds": "Which kind is each source?",
    "how_many": "How many kinds are there?",
    "gaps": "How often a source is seen again, with more kinds",
}
SAYS = {
    "2 over 1": "two kinds, over one",
    "3 over 2": "three kinds, over two",
    "many over 2": "a grid of 35 kinds, over two",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/kinds.json").read_text())
    one = json.loads((HERE / "fits/on_off.json").read_text())["again"]
    if len(fit["many"]["share"]) != 35:
        raise ValueError("the text of the figure `how_many` names the size of the grid")
    seen = all_looks().groupby("source").seen
    data = dict(
        table=seen.agg(lambda s: "".join("01"[int(v)] for v in s)).tolist(),
        kinds=[k[:3] for k in fit["kinds"]],
        looks=fit["looks"],
        places=fit["places"],
        sure=fit["sure"],
        gains=[dict(fit["gains"][k], name=name) for k, name in SAYS.items()],
        again=one["seen"],
        models=dict(one=one["model"], two=fit["model"], many=fit["many"]["model"]),
    )
    print(
        write_page(
            HERE,
            "panel_filter",
            "xev_panel_filter.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "shared.js", HERE / "panel_filter.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
            },
        )
    )
