"""Summers whose laws are known and whose nights remember each other, and what each way to count events says about them."""

from pathlib import Path

import numpy as np
import xarray as xr
from pyrox_xtreme.extraction import decluster_runs, decluster_separation
from storms import CONFIG as KEPT
from storms import level, posterior, read

from geobench.tutorials.climate import SimulatedClimate
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(Path(__file__).with_name("judge.py"))
SEASON = CONFIG["climate"]["season"]
LONG = SEASON[1] - SEASON[0] + 1  # nights of a summer


def climate(memory):
    """València's nights since 2000, without a season: every night has the same law, in spreads."""
    c = dict(CONFIG["climate"])
    nights = read("nights").sel(time=slice(str(c.pop("since")), None)).dropna("time")
    return SimulatedClimate(
        nights.time.dt.dayofyear.values, nights.values, memory=memory, **c
    )


def truth(memory, seed):
    """The night that is passed in one summer of 100, in spreads: from very many summers, and by hand when the nights are independent."""
    law = climate(memory)
    if memory == 0:
        share = (1 - 1 / KEPT["period"]) ** (1 / LONG)
        return float(law.anomaly(np.array(share)))
    rng, part = np.random.default_rng([CONFIG["seed"], 10**6, seed]), 20000
    top = [
        law.draw_anomalies(part, LONG, rng).max(1)
        for _ in range(CONFIG["truth_years"] // part)
    ]
    return float(np.quantile(np.concatenate(top), 1 - 1 / KEPT["period"]))


def ask_all(memory, first, many):
    """The median, the two ends and the number of events of every way, for some records in a row."""
    law, grid = climate(memory), posterior(CONFIG)
    share = 1 - CONFIG["a_year"] / LONG
    u = float(law.anomaly(np.array(share)))
    told = {}
    for seed in range(first, first + many):
        rng = np.random.default_rng([CONFIG["seed"], seed])
        x = law.draw_anomalies(CONFIG["years"], LONG, rng)
        # winters between the summers, so that no event goes on into the next one
        flat = xr.DataArray(
            np.pad(x, ((0, 0), (0, max(CONFIG["quiet"])))).ravel(), dims="time"
        )
        ways = {"all": flat} | {
            f"runs {r}": decluster_runs(flat, u, min_separation=r)
            for r in CONFIG["quiet"]
        }
        ways |= {
            f"peaks {d}": decluster_separation(flat, u, d) for d in CONFIG["apart"]
        }
        for name, kept in ways.items():
            v = kept.values
            found = level(v[v > u] - u, u, CONFIG["years"], grid)
            told.setdefault(name, []).append([*found["level"], found["many"]])
    return told
