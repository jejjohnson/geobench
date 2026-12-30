"""The figures of space × time, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-space-time/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/spacetime.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/spacetime.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import json

import numpy as np
import pandas as pd
from model import HERE, MARGIN, readings

from geobench.tutorials.figures import (
    figure_module,
    pack,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


INTRO = HERE.parent / "gp-four-forms"
FIGURES = {
    "data": "What the satellites see",
    "neighbours": "The 38 neighbours of a node",
    "stack": "Two fields, stacked",
    "fillin": "What the factor fills in",
    "field": "Sea level in 21 steps",
    "dial": "The score against the memory",
    "hidden": "Three passes of hidden satellites",
}
NAMES = {
    "j3n": "Jason-3",
    "s6a-lr": "Sentinel-6A",
    "s3a": "Sentinel-3A",
    "s3b": "Sentinel-3B",
    "c2n": "CryoSat-2",
    "h2b": "HaiYang-2B",
    "swon": "SWOT",
}
COMPLETE = CONFIG[
    "complete"
]  # means of five readings on a pass that crosses the whole box


def tallest_passes(count=3):
    """The hidden passes with the largest range of heights, at most one for each satellite."""
    table = pd.read_csv(HERE / "fits/hidden_passes.csv")
    ours, three = (
        table[table["model"] == name] for name in ("space_time", "three_days")
    )
    passes = (
        ours.groupby(["satellite", "number"])["y"].agg(["size", np.ptp]).reset_index()
    )
    passes = (
        passes[passes["size"] >= COMPLETE]
        .sort_values("ptp", ascending=False)
        .drop_duplicates("satellite")
        .head(count)
    )
    out = []
    for satellite, number in zip(passes["satellite"], passes["number"], strict=True):
        a, b = (
            t[(t["satellite"] == satellite) & (t["number"] == number)].reset_index()
            for t in (ours, three)
        )
        km = np.hypot(a["x"] - a["x"][0], a["z"] - a["z"][0])
        errors = [np.sqrt(np.mean((t["y"] - t["mean"]) ** 2)) for t in (a, b)]
        out.append(
            dict(
                name=NAMES[satellite],
                day=float(a["day"][0]),
                km=rounded(km, 0),
                y=rounded(a["y"], 1),
                ours=rounded(a["mean"], 1),
                bar=rounded(a["sd"], 1),
                three=rounded(b["mean"], 1),
                errors=rounded(errors, 2),
            )
        )
    return out


def figure_data():
    table, best = readings(), json.loads((HERE / "fits/settings.json").read_text())
    memory = pd.read_csv(HERE / "fits/memory.csv")[["memory", "score"]]
    memory = pd.concat(
        [
            memory,
            pd.DataFrame(
                dict(memory=[best["settings"]["memory"]], score=[best["score"]])
            ),
        ]
    ).sort_values("memory")
    with np.load(HERE / "fits/maps.npz") as saved:
        maps = {name: pack(saved[name], scale=10) for name in ("mean", "sd")}
    return dict(
        x=pack(table["x"] - MARGIN), y=pack(table["z"] - MARGIN), v=pack(table["y"], scale=10), of=pack(table["pass"]), day=rounded(table.groupby("pass")["day"].first(), 2), **maps,
        memory=dict(days=rounded(memory["memory"], 2), score=rounded(memory["score"], 1)), best=dict(memory=round(best["settings"]["memory"], 2), score=round(best["score"], 1)), passes=tallest_passes(),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_spacetime.md", [HERE / "spacetime.js"]),
        figure_data(),
    )
    print(
        write_figures(HERE / "html", "spacetime", module, FIGURES, INTRO / "start.css")
    )
