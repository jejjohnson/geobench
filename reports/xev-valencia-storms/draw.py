"""The figures of the page on declustering, from the days and the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-valencia-storms/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/declustering.mjs`, the module with every figure that pyrox's page
loads (`docs/xtreme/figures/declustering.mjs`). The same files go to `docs/apps/browser/data/`, for the page of the bench
`valencia-storms` in the browser.
"""

import json
from pathlib import Path

from storms import CONFIG as SHARED
from storms import read

from geobench.tutorials.figures import (
    figure_module,
    pack,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
REPORTS = HERE.parent
CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit.py")
JUDGE = read_settings(HERE / "judge.py")
BROWSER = REPORTS.parent / "docs/apps/browser/data/valencia-storms"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-trend-season-space/sums.js": ("MONTHS",),
    REPORTS / "xev-seville-hottest-day/seville.js": ("decades", "upright", "arrows"),
}
FIGURES = {
    "record": "Days above a line, and the events among them",
    "scene": "Which days are one event?",
    "counts": "How many events there are, for every choice",
    "gaps": "How far apart are two days above the line?",
    "truth": "Does a range hold the truth, when days or events are counted?",
}
MEMORIES = ("Nights that forget", "A memory of days", "A memory of weeks")


def figure_data():
    fit = json.loads((HERE / "fits/fit.json").read_text())
    judged = json.loads((HERE / "fits/judged.json").read_text())
    return dict(
        years=SHARED["years"],
        halves=FIT["halves"],
        start=CONFIG["start"],
        begin=CONFIG["begin"],
        scenes=CONFIG["scenes"],
        records={
            k: dict(
                line=fit[k]["line"],
                runs=fit[k]["runs"],
                peaks=fit[k]["peaks"],
                tops=fit[k]["tops"],
                values=pack(read(k).values, scale=10, missing=-999),
            )
            for k in ("rain", "nights")
        },
        gaps={
            k: {name: rounded(v, 2) for name, v in fit[k]["gaps"].items()}
            for k in ("rain", "nights")
        },
        judged=[
            dict(
                name=name,
                ways={
                    k: dict(
                        events=round(w["events"], 1), inside=round(100 * w["inside"], 1)
                    )
                    for k, w in judged[str(memory)]["ways"].items()
                },
            )
            for name, memory in zip(MEMORIES, JUDGE["memories"], strict=True)
        ],
    )


if __name__ == "__main__":
    if (SHARED["inside"], FIT["longest_gap"], FIT["below"]) != (0.9, 20, 0.95):
        raise ValueError(
            "the figures, and the page around them, are written for a 90 % range, a band of 95 % and gaps of up to 20 days"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_declustering.md",
        [HERE / "storms.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        sizes = write_figures(
            folder, "declustering", module, FIGURES, REPORTS / "gp-four-forms/start.css"
        )
        print(sizes)
