"""The figures of the page on truncated harmonics, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-buoy-day/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/harmonics.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/harmonics.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import json

import gaussx_infer as gi
import jax.numpy as jnp
import numpy as np
import pandas as pd
from model import DAY, HALF, HERE, JUNE, looks, read

from geobench.tutorials.figures import figure_module, rounded, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = {
    KUROSHIO / "many.js": ("range", "spaced", "choose"),
}
SHOWN = tuple(pd.Timestamp(day) for day in CONFIG["shown"])
FIGURES = {
    "data": "A year of water temperature at one buoy",
    "cosines": "A day from a few cosines",
    "harmonics": "The periodic kernel, cut",
    "rational": "The RBF as one over a polynomial",
    "nats": "What the cuts cost",
    "split": "The slow sea, the day and the rest",
    "phase": "Two looks a day fit many days",
    "looks": "The days between two looks",
}


def figure_data():
    table = read()
    water, days = table["water"], table["wind"].resample("D").mean()
    june = (table.index >= JUNE[0]) & (table.index < JUNE[1])
    year, hidden = np.load(HERE / "fits/year.npz"), np.load(HERE / "fits/hidden.npz")
    nats = json.loads((HERE / "fits/nats.json").read_text(encoding="utf-8"))[
        "two_weeks"
    ]
    errors = pd.read_csv(HERE / "fits/hidden.csv", index_col="way")["to_1630_c"]
    shown = np.flatnonzero((table.index >= SHOWN[0]) & (table.index < SHOWN[1]))
    seen = shown[looks(shown) & water.iloc[shown].notna().to_numpy()]
    half = int((table.index < HALF).sum())
    curves = {
        name: rounded(hidden[name][shown[::3] - half], 2)
        for name in ("page", "alone", "line")
    }
    around = [water.iloc[shown].min(), water.iloc[shown].max()]
    return dict(
        year=rounded(water[::12], 1),
        two=rounded(water[june], 1),
        wind=rounded(days[(days.index >= JUNE[0]) & (days.index < JUNE[1])], 1),
        mean=rounded(year["mean_day"], 3),
        slow=rounded(year["slow"], 2),
        slow_bar=rounded(year["slow_bar"], 3),
        day=rounded(year["day"], 3),
        day_bar=rounded(year["day_bar"], 3),
        rest=rounded(year["rest"], 3),
        k=[
            rounded(
                gi.sde_autocovariance(
                    gi.RBFSDE(jnp.ones(()), jnp.ones(()), order=p),
                    jnp.linspace(0, 3, 61),
                ),
                4,
            )
            for p in range(1, 9)
        ],
        nats={
            name: [float(f"{one['nats']:.3g}") for one in nats[name]]
            for name in ("J", "P", "matern")
        },
        hidden=dict(
            curves,
            water=rounded(water.iloc[shown[::3]], 1),
            bar=rounded(hidden["page_bar"][shown[::3] - half], 3),
            looks=[
                [round(float((k - shown[0]) / DAY), 3), float(water.iloc[k])]
                for k in seen
            ],
            first=SHOWN[0].day,
            range=[round(float(around[0]) - 0.4, 1), round(float(around[1]) + 0.2, 1)],
        ),
        errors={
            name: round(float(errors[name]), 3) for name in ("page", "alone", "line")
        },
    )


if __name__ == "__main__":
    module = with_data(
        figure_module(
            INTRO / "start.js", "gp_harmonics.md", [HERE / "buoy.js"], BORROWED
        ),
        figure_data(),
    )
    print(
        write_figures(HERE / "html", "harmonics", module, FIGURES, INTRO / "start.css")
    )
