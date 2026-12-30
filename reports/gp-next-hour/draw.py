"""The figures of the page on what passes between the layers, from the readings and the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-next-hour/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/between.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/between.mjs`).
"""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import (
    figure_module,
    pack,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
MODEL = read_settings(HERE / "model.py")
SWEEP = read_settings(HERE / "sweep.py")
ONE = read_settings(HERE / "one.py")
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-four-forms/start.js": ("range", "normals"),
    REPORTS / "gp-many-functions/many.js": ("unpack", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
}
FIGURES = {
    "day": "Will the sun be out in an hour?",
    "through": "A hidden number goes through the second layer",
    "logs": "The average of the logs, or the log of the average",
    "kinds": "Every model at four stations",
    "ranks": "Where the truth falls in the forecast",
    "ways": "How many ways through the stack",
}


def days(one):
    """The traces of the days that are shown, the hours that have a forecast, and the forecasts."""
    with np.load(HERE / "data/sun.npz") as file:
        clear, first = (
            file[ONE["station"]] / 1000.0,
            float(file[f"{ONE['station']}_first"]) / 1440
            + float(file[f"{ONE['station']}_place"][1]) / 360,
        )  # by the sun, not by UTC
    clear[clear < 0] = np.nan
    time = first + np.arange(len(clear)) * 5 / 1440
    names, at, hours, trace = [], [], [], []
    for day in ONE["days"]:
        when = (np.datetime64("2024-01-01") + np.timedelta64(day, "D")).item()
        names.append(f"{when.day} {when:%B}")
        rows = np.nonzero(one["day"].astype(int) == day)[0]
        light = np.nonzero((time.astype(int) == day) & np.isfinite(clear))[0]
        light = np.arange(light[0], light[-1] + 1)
        at.append(rows.tolist())
        hours.append(rounded(24 * (one["day"][rows] - day), 3))
        trace.append(
            dict(
                hours=rounded(24 * (time[light] - day), 3),
                clear=rounded(clear[light], 2),
            )
        )
    density = {
        k: pack(np.minimum(one[f"{k}_density"], 300), scale=100) for k in ONE["models"]
    }
    return dict(
        names=names,
        start=at[0].index(int(one["example"])),
        at=at,
        hours=hours,
        trace=trace,
        later=rounded(one["later"], 3),
        grid=rounded(one["grid"], 3),
        density=density,
    )


def figure_data():
    with np.load(HERE / "fits/one.npz") as file:
        one = {k: file[k].astype(float) for k in file.files}
    rows = [
        r
        for part in ("kinds", "numbers")
        for r in json.loads((HERE / f"fits/{part}.json").read_text())
    ]
    plain = [r for r in rows if not {"ways", "weight"} & set(r)]
    names = list(dict.fromkeys(r["kind"] for r in plain))
    at = lambda kind, what, seeds, rows=plain: [
        np.mean(
            [
                r[what]
                for r in rows
                if r["kind"] == kind and r["station"] == s and r["seed"] in seeds
            ],
            0,
        )
        for s in SWEEP["station"]
    ]
    h, mean, sd = one["points_log_curve"]
    order = np.argsort(one["points_log_points"][0])
    points, share = one["points_log_points"][:, order]
    many, first = sorted([*SWEEP["ways"], MODEL["ways"]]), SWEEP["seeds"][:1]
    swept = {
        k: [
            np.mean(
                at(
                    k,
                    "nats",
                    first,
                    plain
                    if n == MODEL["ways"]
                    else [r for r in rows if r.get("ways") == n],
                )
            )
            for n in many
        ]
        for k in ("samples_log", "points_log")
    }
    usual = np.mean(at("samples_mean", "nats", first))
    low, high = (
        min(usual, *map(min, swept.values())),
        max(usual, *map(max, swept.values())),
    )
    like, apart = one["like"], CONFIG["apart"]
    return dict(
        days=days(one), like=rounded(like, 3), share=round(float((like < apart).mean()), 2),
        stack=dict(start=rounded(one["points_log_number"][:, int(one["example"])], 2), points_log=dict(curve=dict(h=rounded(h, 3), mean=rounded(mean, 4), sd=rounded(sd, 4)), points=rounded(points, 4), share=rounded(share, 4), noise=float(one["points_log_noise"]))),
        kinds={k: {m: rounded(at(k, m, SWEEP["seeds"]), 4) for m in ("nats", "crps")} for k in names},
        ranks={k: rounded(20 * np.mean(at(k, "ranks", SWEEP["seeds"]), 0), 3) for k in ONE["models"]},
        ways=dict(many=many, one=round(float(usual), 4), range=[round(float(low) - 0.04, 3), round(float(high) + 0.04, 3)], ticks=rounded(np.arange(np.ceil(low * 5) / 5, high + 0.04, 0.1), 2), **{k: rounded(v, 4) for k, v in swept.items()}),
    )  # fmt: skip


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "gp_between.md",
        [HERE / "between.js"],
        BORROWED,
    )
    print(
        write_figures(
            HERE / "html",
            "between",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
