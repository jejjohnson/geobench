"""How uneven is the histogram of a perfect forecast? Records are drawn from the fitted GP and forecast with the same GP, for
as many months as in the real test. The forecasts overlap, so the histograms are more uneven than those of independent ones."""

import json

import numpy as np
from diagnostix.skill import pit_gaussian
from model import covariance, forecast
from nino import HERE, Record
from scipy.stats import binom

from geobench.tutorials.settings import read_settings


CONFIG, SETUP = read_settings(__file__), read_settings(HERE / "forecast.py")
LEADS, PAST, BINS = SETUP["leads"], SETUP["past"], SETUP["bins"]


if __name__ == "__main__":
    record, fits = Record(), json.loads((HERE / "fits/forecast.json").read_text())
    starts, rng = record.starts(LEADS), np.random.default_rng(CONFIG["seed"])
    first = starts[0] + 1 - PAST
    size, month = (
        starts[-1] + LEADS + 1 - first,
        record.month[starts[:, None] + np.arange(1, LEADS + 1)],
    )
    out, edge = {}, (1 - SETUP["level"]) / 2
    for kind, real in fits["settings"].items():
        s = np.array(real["logs"])
        L = np.linalg.cholesky(np.asarray(covariance(kind, s, record, first, size)))
        counts, wide, inside = [], [], []
        for done in range(0, CONFIG["records"], CONFIG["at_once"]):
            y = np.zeros(
                (min(CONFIG["at_once"], CONFIG["records"] - done), len(record.y))
            )
            y[:, first : first + size] = rng.standard_normal((len(y), size)) @ L.T
            mean, C = forecast(kind, s, record, starts, PAST, LEADS, y)
            pits = np.asarray(
                pit_gaussian(
                    mean,
                    np.sqrt(np.diagonal(C, axis1=1, axis2=2)),
                    y[:, starts[:, None] + np.arange(1, LEADS + 1)],
                )
            )
            hits = np.abs(pits - 0.5) < 0.5 - edge
            by_month = np.array(
                [
                    [hits[:, month[:, h] == m, h].mean(1) for m in range(12)]
                    for h in range(LEADS)
                ]
            )  # lead, month, record
            counts += [
                [np.histogram(pit[:, h], BINS, (0, 1))[0] for h in range(LEADS)]
                for pit in pits
            ]
            wide += list((by_month.max(1) - by_month.min(1)).T)
            inside += list(hits.mean(1))
        counts, wide, inside = np.array(counts), np.array(wide), np.array(inside)
        real = fits["models"][kind]
        # χ² against an even histogram, and the spread of the coverage between the months: how many perfect forecasts are as bad?
        # Shares of 46 cases often tie, and a tie counts as "as bad": hence the 1e-9.
        even = len(starts) / BINS
        bad, months = ((counts - even) ** 2 / even).sum(2), np.array(real["by_month"])
        mine = ((np.array(real["histogram"]) - even) ** 2 / even).sum(1)
        out[kind] = dict(
            low=np.quantile(counts, 0.05, (0, 2)).tolist(), high=np.quantile(counts, 0.95, (0, 2)).tolist(),
            coverage=np.quantile(inside, [0.05, 0.95], 0).T.tolist(), spread=np.quantile(wide, [0.5, 0.95], 0).T.tolist(),
            as_uneven=(bad >= mine).mean(0).tolist(), as_seasonal=(wide >= months.max(1) - months.min(1) - 1e-9).mean(0).tolist(),
        )  # fmt: skip
        for h in (0, 2, 5, 11):
            print(
                kind,
                h + 1,
                {k: np.round(v[h], 3).tolist() for k, v in out[kind].items()},
                "spread here",
                (months[h].max() - months[h].min()).round(2),
            )
    # a perfect forecast of one calendar month: one case a year, so nearly independent
    out["one_month"] = (
        binom.ppf([0.05, 0.95], len(starts) // 12, SETUP["level"]) / (len(starts) // 12)
    ).tolist()
    (HERE / "fits/fair.json").write_text(json.dumps(out))
