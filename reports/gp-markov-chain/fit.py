"""Fit the chain to the two years of the page and to the 26 years of the buoy, and look into the silent months.

    pixi run dvc repro reports/gp-markov-chain/dvc.yaml:fit

Writes `fits/settings.csv` (the four settings: from the two years with both
instruments and with each alone, from the whole record and from its halves), `fits/shared.csv` (do the errors of two
nights look alike?), `fits/memory.csv` (the best score
for each memory) and `fits/years.csv` (the best guess and its error bar on every day of the two years, with the
buoy, the satellite and both). Those use the size and the memory of the long record, and the noise of the two years.
"""

import numpy as np
import pandas as pd
from model import (
    FIRST_GUESS,
    HALVES,
    HERE,
    NAMES,
    NOISE_FLOOR_C,
    PAGE,
    anomalies,
    fit,
    posterior,
    readings,
    usual,
)
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


MEMORIES = np.geomspace(*CONFIG["memories"])  # days
LAGS = list(CONFIG["lags"])  # days between two nights
STEP = CONFIG["step"]  # of a logarithm, for the curvature at the best settings


def two_years():
    """The anomalies of the page, the season and the offset of the satellite."""
    table = readings()
    season = usual(table["buoy"])[PAGE]
    table = table[PAGE]
    offset = (table["satellite"] - table["buoy"]).mean()
    return table, season, offset, anomalies(table, season, offset)


def long_record(part=slice(None)):
    """The anomalies of all 26 years, or a part of them with its own season. The satellites changed, so each
    calendar year has its own offset."""
    table = readings()[part]
    apart = table["satellite"] - table["buoy"]
    offset = apart.groupby(table.index.year).transform("mean")
    return table.index, anomalies(table, usual(table["buoy"]), offset)


def shared_errors(days, record):
    """Do two nights share an error? The correlation of satellite minus buoy, against the days between them."""
    apart = pd.Series(record[1] - record[0], index=np.arange(len(days))).dropna()
    first, second = np.triu_indices(len(apart), 1)
    lag = apart.index.to_numpy()[second] - apart.index.to_numpy()[first]
    product = apart.to_numpy()[first] * apart.to_numpy()[second] / apart.var()
    pairs = pd.DataFrame({"days_between": pd.cut(lag, LAGS), "correlation": product})
    return pairs.groupby("days_between", observed=True)["correlation"].agg(
        ["mean", "size"]
    )


def spread(y, theta):
    """The error bars of the logarithms, from the curvature of the score; a setting on its floor has none."""
    free = np.flatnonzero(np.exp(theta) > NOISE_FLOOR_C * 1.001)
    slopes = [
        (posterior(y, theta + step)[3] - posterior(y, theta - step)[3]) / (2 * STEP)
        for step in STEP * np.eye(len(theta))[free]
    ]
    found = np.full(len(theta), np.nan)
    found[free] = np.sqrt(np.diag(np.linalg.inv(-np.array(slopes)[:, free])))
    return found


def with_memory(y, memory):
    """The best score that this memory allows, the other settings fitted again."""
    others = [0, 2, 3]

    def cost(part):
        _, _, score, slope = posterior(y, np.insert(part, 1, np.log(memory)))
        return -score, -slope[others]

    floor = np.log(NOISE_FLOOR_C)
    found = minimize(cost, FIRST_GUESS[others], jac=True, method="L-BFGS-B", bounds=[(None, None), (floor, None), (floor, None)])  # fmt: skip
    return -found.fun


if __name__ == "__main__":
    table, season, offset, y = two_years()
    (HERE / "fits").mkdir(exist_ok=True)
    only = {"both": y, "buoy": y.copy(), "satellite": y.copy()}
    only["buoy"][1] = np.nan
    only["satellite"][0] = np.nan
    days, record = long_record()
    parts = only | {"record": record}
    for name, half in HALVES.items():
        parts[name] = long_record(half)[1]

    rows = []
    for name, part in parts.items():
        theta, score = fit(part)
        bars = (
            np.full(4, np.nan) if name in ("buoy", "satellite") else spread(part, theta)
        )
        for setting, value, bar in zip(NAMES, theta, bars):
            unused = (
                name in ("buoy", "satellite")
                and setting.startswith("noise")
                and name not in setting
            )
            rows.append(
                [
                    name,
                    setting,
                    np.nan if unused else np.exp(value),
                    np.exp(value - 2 * bar),
                    np.exp(value + 2 * bar),
                    score,
                ]
            )
        if name == "both":
            instruments = theta[2:]
        if name == "record":
            sea = theta[:2]
    settings = pd.DataFrame(
        rows, columns=["fitted_to", "setting", "value", "low", "high", "score"]
    )
    settings.to_csv(HERE / "fits/settings.csv", index=False, float_format="%.6g")

    shared = shared_errors(days, record)
    shared.to_csv(HERE / "fits/shared.csv", float_format="%.4f")

    curve = {
        name: [with_memory(parts[name], memory) for memory in MEMORIES]
        for name in ("both", "record")
    }
    pd.DataFrame({"memory_days": MEMORIES} | curve).to_csv(
        HERE / "fits/memory.csv", index=False, float_format="%.6f"
    )

    out = pd.DataFrame({"season": season, "buoy": y[0], "satellite": y[1]})
    best = np.concatenate([sea, instruments])
    for name, part in only.items():
        mean, variance, _, _ = posterior(part, best)
        out[f"mean_{name}"], out[f"sd_{name}"] = mean, np.sqrt(variance)
    out.round(5).to_csv(HERE / "fits/years.csv", index_label="date")

    print(
        settings.to_string(),
        f"\noffset {offset:.3f}, first guess {posterior(y, FIRST_GUESS)[2]:.2f}",
    )
    print(shared)
    silent = out["2012-12-24":"2013-06-13"]
    print(silent.filter(like="sd_").agg(["mean", "max", "median"]))
    print(out.loc["2013-03-20"])
