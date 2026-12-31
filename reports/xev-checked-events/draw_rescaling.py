"""The figures of tutorial 18.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-checked-events/dvc.yaml:draw_rescaling
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fit_corrected import corrected
from figures import BORROWED, BROWSER, REPORTS, packed
from quakes import DAYS, SEEN, START
from rescaling import CHECKS, CONFIG as RULES, MODELS, quakes_with_sizes, rescaled
from scipy import stats

from geobench.tutorials.figures import rounded
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
FITTED = read_settings(HERE / "fit_rescaling.py")
BENCH = "central-italy-clocks"
FIGURES = {
    "clocks": "The same quakes on two clocks",
    "sorted": "The gaps on the clock, against the ones that they should be",
    "ahead": "How far the count runs ahead of the clock",
    "neighbours": "What kind of gap follows what kind of gap",
    "study": "Which check finds which mistake",
}


def day_of(when):
    return (pd.Timestamp(when) - START).total_seconds() / 86400


def band(n, ranks):
    """The 90 % range of some of the n sorted gaps, if the gaps are exponential with mean 1."""
    ends = [stats.beta.ppf(q, ranks, n + 1 - ranks) for q in (0.05, 0.95)]
    return rounded(-np.log1p(-np.array(ends)), 3)


def period(name, fit, numbers, times, sizes, start, end):
    """The clock of one model over one period, with its sorted gaps and what the checks say."""
    ticks, last = rescaled(name, numbers, times, sizes, start, end)
    gaps, n = np.sort(np.diff(ticks, prepend=0.0)), len(ticks)
    # some of the gaps, and all of the largest ones
    some = np.linspace(1, n, CONFIG["points"]).astype(int)
    ranks = np.union1d(some, np.arange(n - CONFIG["largest"], n) + 1)
    return dict(
        ticks=packed(ticks),
        last=round(last, 2),
        ranks=ranks.tolist(),
        gaps=rounded(gaps[ranks - 1], 3),
        band=band(n, ranks),
        checks=rounded([fit["checks"][c] for c in CHECKS], 3),
    )


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/rescaling.json").read_text())
    times, sizes = quakes_with_sizes()
    models = {}
    for name, m in fit["models"].items():
        whole, hidden = m["whole"], m["hidden"]
        models[name] = dict(
            whole=period(name, whole, whole["numbers"], times, sizes, 0.0, DAYS)
            | dict(limits=rounded([whole["against"][c]["limit"] for c in CHECKS], 4)),
            hidden=period(name, hidden, hidden["numbers"], times, sizes, SEEN, DAYS),
        )
    assert list(models) == list(MODELS)
    fixed = json.loads((HERE / "fits/corrected.json").read_text())
    when, how, _ = corrected()
    ticks, last = rescaled("sizes", fixed["numbers"], when, how, 0.0, DAYS)
    limits = rounded([fixed["against"][c]["limit"] for c in CHECKS], 4)
    data = dict(
        start=START.strftime("%Y-%m-%d"),
        days=DAYS,
        seen=SEEN,
        times=packed(times),
        windows=[[w, day_of(a), day_of(b)] for w, a, b in CONFIG["windows"]],
        models=models,
        fixed=dict(ticks=packed(ticks), last=round(last, 2), limits=limits),
        lengths=RULES["lengths"],
        study={
            name: [
                rounded([rows[str(n)][c] for c in CHECKS], 3) for n in RULES["lengths"]
            ]
            for name, rows in fit["study"].items()
        },
        alarm=FITTED["alarm"],
    )
    print(
        write_page(
            HERE,
            "rescaling",
            "xev_rescaling.md",
            BROWSER / BENCH,
            FIGURES,
            data,
            drawing=[REPORTS / "xev-central-italy/quakes.js", HERE / "rescaling.js"],
            borrowed=BORROWED,
        )
    )
