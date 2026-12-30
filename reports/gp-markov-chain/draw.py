"""The figures of the page on a Markov chain, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-markov-chain/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/chain.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/chain.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import numpy as np
import pandas as pd
from fit import two_years
from model import HERE

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = {
    KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose"),
}
FIGURES = {
    "data": "One buoy, one satellite and a long silence",
    "matrices": "The same twelve days, written twice",
    "neighbours": "Only the nearest known day on each side counts",
    "add": "Every reading is an addition",
    "sweep": "One sweep forward, one back",
    "score": "The score against the memory",
    "result": "The silent months, filled in",
    "hidden": "Hide good days, and predict them",
}


def below(score):
    return (score - score.max()).round(3).tolist()


def figure_data():
    table, season, offset, _ = two_years()
    years = pd.read_csv(HERE / "fits/years.csv")
    memory = pd.read_csv(HERE / "fits/memory.csv")
    scores = pd.read_csv(HERE / "fits/scores.csv")
    night = table["satellite"].to_numpy()
    seen = np.flatnonzero(np.isfinite(night))
    return dict(
        buoy=[None if np.isnan(v) else round(v, 2) for v in table["buoy"].tolist()],
        season=season.round(3).tolist(),
        sat=[[int(t), round(float(night[t]), 2)] for t in seen],
        offset=round(float(offset), 3),
        memory=dict(days=memory["memory_days"].round(3).tolist(), page=below(memory["both"]), record=below(memory["record"])),
        years={name: dict(mean=pack(years[f"mean_{name}"], scale=1000), sd=pack(years[f"sd_{name}"], scale=1000)) for name in ("buoy", "satellite", "both")},
        hidden=dict(days=sorted(scores["days"].unique().tolist()), error={name: part.sort_values("days")["error_c"].round(5).tolist() for name, part in scores.groupby("method")}),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_chain.md", [HERE / "chain.js"], BORROWED),
        figure_data(),
    )
    print(write_figures(HERE / "html", "chain", module, FIGURES, INTRO / "start.css"))
