"""The figures of tutorial 20.5, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-permian-looks/dvc.yaml:draw_is_it_on
"""

import json

from looks import HERE

from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings

FITTED = read_settings(HERE / "fit_now.py")
REPORTS = HERE.parent
BENCH = "permian-is-it-on-now"
FIGURES = {
    "now": "Four sources, followed from look to look",
    "empties": "How many empty looks until we believe it's off?",
    "rules": "Who forecasts the next look best?",
    "honest": "Does the chance come true?",
}
SAYS = {
    "usual": "the usual share of all sources",
    "share": "the share seen so far",
    "one": "one kind of chain",
    "last": "as in the last look",
    "two": "two kinds of chain",
    "many": "many kinds of chain",
    "logistic": "a regression made for it",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/now.json").read_text())
    winds = FITTED["winds"]
    data = dict(
        shown=fit["shown"],
        empties=dict(n=FITTED["empties"], winds=winds)
        | {
            who: [fit["empties"][f"{who} {w:g}"] for w in winds]
            for who in ("once", "often")
        },
        rules=[
            dict(
                key=k,
                name=name,
                ours=k in ("one", "two", "many"),
                **{v: fit["scores"][k][v] for v in ("square", "parts", "less")},
            )
            for k, name in SAYS.items()
        ],
        honest=fit["honest"],
    )
    print(
        write_page(
            HERE,
            "is_it_on",
            "xev_is_it_on.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "shared.js", HERE / "is_it_on.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
            },
        )
    )
