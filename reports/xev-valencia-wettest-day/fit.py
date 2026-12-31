"""The fits of both laws to the wettest days. Writes `fits/fit.json` (what the page says) and `fits/draws.npz` (what the figures draw)."""

import json

import numpy as np
import pandas as pd
from numpyro.diagnostics import summary
from rain import HERE, NAMES, level, load, made, nuts, on_grid, survival
from rain import CONFIG as RAIN
from scipy.stats import genextreme, kendalltau, norm

from geobench.tutorials.globe import equal_area_map
from geobench.tutorials.grids import weighted_quantiles
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
T, ENDS = (
    CONFIG["period"],
    (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2),
)
NEVER = -1e4  # a log-density below this is that of a law which rules the year out, and is counted instead of added, or it would swallow the other years
SEVILLE = HERE.parent / "xev-seville-hottest-day"


def three(v):
    """Median, and the two ends of the interval."""
    return [float(q) for q in np.quantile(v, ENDS)]


def spread_out(levels):
    """Which draws the figures get: evenly over the sorted levels, so that they give the same median and ends as all of them."""
    return np.argsort(levels)[
        np.linspace(0, len(levels) - 1, CONFIG["kept"]).round().astype(int)
    ]


def told(law, y, storm):
    """What one fit says, and its draws."""
    draws, lost = nuts(y, law)
    chains, flat = (
        summary(draws, group_by_chain=True),
        [draws[k].reshape(-1) for k in NAMES[law]],
    )
    chance = survival(law, storm, *flat)
    out = dict(
        zip(NAMES[law], map(three, flat), strict=True),
        levels={str(t): three(level(law, t, *flat)) for t in CONFIG["periods"]},
    )
    out["storm"] = dict(
        period=three(1 / np.maximum(chance, 1e-300)), averaged=float(1 / chance.mean())
    )
    out["best"] = [float(np.median(v)) for v in flat]
    out["below_zero"] = float(1 - survival(law, 0.0, *out["best"]))
    return dict(
        out,
        divergences=lost,
        r_hat=max(float(v["r_hat"]) for v in chains.values()),
        n_eff=min(float(v["n_eff"]) for v in chains.values()),
    ), flat


def of_all(v, storm):
    """A normal law by hand: a mean, a standard deviation, and what they say about the storm."""
    m, s = float(v.mean()), float(v.std(ddof=1))
    return dict(
        count=len(v),
        mean=m,
        sd=s,
        away=(storm - m) / s,
        log10_chance=float(norm.logsf(storm, m, s) / np.log(10)),
        below_zero=float(norm.cdf(0, m, s)),
        above=int((v > m + 3 * s).sum()),
        expected=float(len(v) * norm.sf(3)),
    )


if __name__ == "__main__":
    days, months, top = load()
    years, y = top.index.to_numpy(), top.rain.to_numpy()
    storm = float(top.rain[CONFIG["storm"]])
    wet = days.rain[days.rain >= RAIN["wet"]]
    out = dict(
        storm=dict(value=storm, day=str(top.day[CONFIG["storm"]].date())),
        first=int(years[0]),
        last=int(years[-1]),
    )
    out["by_hand"] = {
        name: of_all(v, storm)
        for name, v in dict(every=days.rain, wet=wet, top=top.rain).items()
    }
    out["by_hand"]["without"] = dict(
        every=float(days.rain[days.rain != storm].mean()),
        top=float(top.rain[top.rain != storm].mean()),
    )
    out["share"] = float((top.rain / days.rain.groupby(days.index.year).sum()).mean())
    test = kendalltau(years, y)
    out["kendall"] = dict(tau=float(test.statistic), p=float(test.pvalue))

    # the two laws, with the storm and without it
    saved = {}
    for law in NAMES:
        out[law], flat = told(law, y, storm)
        some = spread_out(level(law, T, *flat))
        saved |= {f"{law}_{k}": v[some] for k, v in zip(NAMES[law], flat, strict=True)}
        out[law]["without"] = told(law, y[years != CONFIG["storm"]], storm)[0]

    # the GEV with no prior; SciPy's c is −ξ
    c, place, width = genextreme.fit(y)
    out["likelihood"] = dict(
        shape=float(-c), level=float(genextreme.isf(1 / T, c, place, width))
    )

    # on a grid: the fit again, every year left out once, and the record as it grew
    for law, axes in CONFIG["grids"].items():
        grid = on_grid(law, axes)
        cells = [grid.cells[k] for k in NAMES[law]]
        at_level, above = level(law, T, *cells), survival(law, storm, *cells)
        total, never, growing = 0.0, 0, []
        for year, value in zip(years, y, strict=True):
            one = grid.each(value)
            total, never = total + np.where(one > NEVER, one, 0), never + (one <= NEVER)
            if year >= CONFIG["first_end"]:
                w = grid.weights(np.where(never, -np.inf, total))
                growing.append(
                    [
                        int(year),
                        *weighted_quantiles(at_level, w, ENDS).tolist(),
                        float(1 / (w @ above)),
                    ]
                )
        out[law] |= dict(
            growing=growing,
            grid=dict(
                level=weighted_quantiles(at_level, w, ENDS).tolist(),
                averaged=float(1 / (w @ above)),
            ),
        )
        left = []
        for value in y:
            one = grid.each(value)
            w = grid.weights(
                np.where(
                    never - (one <= NEVER),
                    -np.inf,
                    total - np.where(one > NEVER, one, 0),
                )
            )
            left.append(float(np.log(w @ np.exp(one))))
        out[law]["left_out"] = left
    gain = np.array(out["gev"]["left_out"]) - np.array(out["normal"]["left_out"])
    out["gain"] = dict(
        all=float(gain.sum()),
        storm=float(gain[years == CONFIG["storm"]][0]),
        error=float(gain.std(ddof=1) * len(gain) ** 0.5),
        better=int((gain > 0).sum()),
    )

    # each wettest day against its fitted place, and what chance does to records of this length
    rank, seen = (np.arange(1, len(y) + 1) - 0.5) / len(y), np.sort(y)
    uniform = np.random.default_rng(CONFIG["seed"]).uniform(
        size=(CONFIG["chance"], len(y))
    )
    for law in NAMES:
        best = out[law]["best"]
        low, high = np.quantile(np.sort(made(law, uniform, *best), 1), ENDS[1:], 0)
        out[law]["check"] = dict(
            fitted=made(law, rank, *best).tolist(),
            low=low.tolist(),
            high=high.tolist(),
            outside=int(((seen < low) | (seen > high)).sum()),
        )

    # the same normal law for the hottest days of Seville (tutorial 1.1), with the priors of that report
    hot = pd.read_csv(
        SEVILLE / "data/noaa.csv", index_col="day", parse_dates=True
    ).highest
    asked = read_settings(SEVILLE / "seville.py")
    hot = hot[hot.index.year <= asked["last"]]
    hot = hot.groupby(hot.index.year).max()
    draws, _ = nuts(hot.to_numpy(), "normal", asked["prior"])
    flat = [draws[k].reshape(-1) for k in NAMES["normal"]]
    some = spread_out(level("normal", T, *flat))
    saved |= {
        f"seville_{k}": v[some] for k, v in zip(NAMES["normal"], flat, strict=True)
    }
    out["seville"] = dict(
        maxima=hot.tolist(),
        first=int(hot.index[0]),
        levels={str(t): three(level("normal", t, *flat)) for t in CONFIG["periods"]},
        gev=json.loads((SEVILLE / "fits/fit.json").read_text())["levels"],
    )

    # AEMET against NOAA, and the October of 2024 here and inland
    both = ~months.filled
    out["agree"] = dict(
        months=int(both.sum()),
        wettest=float((months.wettest - months.noaa)[both].abs().max()),
        missing=[str(m)[:7] for m in months.index[months.filled]],
        days=int(
            len(pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31")) - len(days)
        ),
        totals=float((months.total - months.noaa_total)[both].abs().max()),
    )
    inland = pd.read_csv(HERE / "data/inland.csv", index_col="month").loc[
        CONFIG["october"]
    ]
    here = months.loc[CONFIG["october"]].iloc[0]
    apart = np.linalg.norm(equal_area_map(inland.lat, inland.lon, (here.lat, here.lon)))
    out["october"] = dict(
        day=inland.day,
        inland=float(inland.wettest),
        here=float(days.rain[inland.day]),
        here_month=float(here.wettest),
        apart=float(apart),
    )
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(HERE / "fits/draws.npz", **saved)
