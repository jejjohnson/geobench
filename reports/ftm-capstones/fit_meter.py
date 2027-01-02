"""The numbers of 35.5: what satellite teams and our own chain said of leaks whose gas went
through a meter, and how often the error bars held what the meter read."""

import json
import sys
from functools import cache

import numpy as np
import pandas as pd
from chain import Winds
from shelf import HERE, REPORTS, save

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


sys.path += [
    str(REPORTS / f"ftm-{n}")
    for n in ("detection", "persistency", "band-ratios", "full-light")
]

from fit_slab_or_layers import air_mass  # isort: skip
from gas import plant, tables  # isort: skip
from pictures import ELEVEN, TWELVE, Site  # isort: skip
from plant import CONFIG as PLANT, turned  # isort: skip
from watch import CONFIG as WATCH, places, reading_at, readings, shapes, slope  # isort: skip


CONFIG = read_settings(__file__)
ASSUMED = WATCH["plume"]["wind"]
WINDS = read_settings(REPORTS / "ftm-near-ground/fit_winds.py")


# ---- the teams' bars
def off(d):
    """How many of its own sigmas a rate lies from the meter's: above zero if the meter
    read more than the team said. A bar may be longer on one side."""
    side = np.where(d.rate < d.said, d.said - d.low, d.high - d.said)
    return ((d.rate - d.said) / side).to_numpy()


def held(z, factor=1.0):
    return [float(np.mean(np.abs(z) < k * factor)) for k in CONFIG["sigmas"]]


def redrawn(d, rng, value):
    """The 90 % range of a number when the passes are drawn again: all teams that
    looked at one pass share its wind, so they aren't independent."""
    groups = [g for _, g in d.groupby("time")]
    draws = []
    for _ in range(CONFIG["redraws"]):
        some = pd.concat(
            [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        )
        draws.append(value(some))
    return np.quantile(draws, [0.05, 0.95], axis=0)


def stretch(d):
    """The factor on every bar that makes a 90 % bar hold nine in ten."""
    wide = CONFIG["sigmas"][CONFIG["levels"].index(0.9)]
    return float(np.quantile(np.abs(off(d)), 0.9) / wide)


def teams(rng):
    d = pd.read_csv(HERE / "data/claims.csv", dtype={"test": str})
    own = d[d.brackets & (d.stage == 1)]
    d = d[~d.brackets]
    out = dict(
        brackets=dict(
            count=len(own),
            hold=int(((own.low <= own.rate) & (own.rate <= own.high)).sum()),
            rows=own[["test", "rate", "said", "low", "high"]].to_numpy().tolist(),
        )
    )
    for (test, stage), g in d.groupby(["test", "stage"]):
        ratio = np.log(g.said / g.rate)
        out[f"{test}_{stage}"] = dict(
            count=len(g),
            passes=int(g.time.nunique()),
            holds=held(off(g)),
            range=redrawn(g, rng, lambda s: held(off(s))),
            stretch=stretch(g),
            stretch_range=redrawn(g, rng, stretch),
            middle=float(np.exp(ratio.median())),
            spread=float(ratio.std()),
            claimed=float(((g.high - g.low) / 2 / g.said).median()),
            within_half=float((np.abs(g.said / g.rate - 1) < 0.5).mean()),
            rows=[
                [r.team, r.satellite, r.time, r.rate, r.said, r.low, r.high]
                for r in g.itertuples()
            ],
        )
    blind = {t: d[(d.test == t) & (d.stage == 1)] for t in ("2021", "2022")}
    again = ["test", "team", "satellite", "time"]
    for t, g in blind.items():
        told = d[(d.test == t) & (d.stage == 2)]
        both = g.merge(told, on=again, suffixes=("", "_told"))
        pair = [both, both[[c for c in both if c.endswith("_told")]]]
        pair[1] = pair[1].rename(columns=lambda c: c.removesuffix("_told"))
        out[f"{t}_both"] = dict(
            count=len(both),
            holds=[held(off(p)) for p in pair],
            spread=[float(np.log(p.said / p.rate).std()) for p in pair],
        )
        # the same bars, cut by what the meter read
        cut = pd.cut(g.rate, CONFIG["sizes"])
        out[f"{t}_sizes"] = [
            [int(k.left), int(k.right), len(s), held(off(s))[2]]
            for k, s in g.groupby(cut, observed=True)
        ]
    first, then = (off(d[(d.test == t) & (d.stage == 1)]) for t in ("2021", "2022"))
    wide = {t: out[f"{t}_1"]["stretch"] for t in ("2021", "2022")}
    return out | dict(
        learned=dict(
            from_2021=held(then, wide["2021"]), from_2022=held(first, wide["2022"])
        )
    )


# ---- our own chain for Sentinel-2
@cache
def given():
    with np.load(REPORTS / "ftm-persistency/fits/torn.npz") as f:
        made = f["gas"]
    return tables(), places(), shapes(), made


def one_pass(number, site, when, winds):
    """The detector of chapter 26 at the pad, in one pass: its reading, what it reads at
    places without gas, and at our own leaks in the same picture."""
    table, at, forms, made = given()
    rng = np.random.default_rng([CONFIG["seed"], number])
    sites = Site(site)
    k = sites.day.index(when[:10].replace("-", ""))
    about = sites.about[k]
    of = table[about["craft"]]
    path = air_mass(about["sun"], about["view"])
    logs = lambda j: np.log(sites.bands[j][ELEVEN] / sites.bands[j][TWELVE])
    s = logs(k) - np.median([logs(j) for j in sites.others(k)], 0)
    s -= np.median(s)
    steep = slope(of, path)
    best, _ = readings(s, forms, steep)
    empty = best[tuple(at.T)]
    half = WATCH["plume"]["half"] + WATCH["reach"] + 1
    rows = []
    for _ in range(CONFIG["each"]):
        row, column = at[rng.integers(len(at))]
        turn = rng.uniform(0, 2 * np.pi)
        gas = turned(made[rng.integers(len(made))], turn, 2 * half)
        cut = np.s_[row - half : row + half, column - half : column + half]
        for rate in PLANT["rates"]:
            new = plant(1.0, 1.0, rate * gas, of, path)
            extra = np.log(new[0] / new[1])
            rows.append(
                [rate, reading_at(s[cut] + extra, forms, steep, (half, half))[0]]
            )
    r, c = WATCH["source"]
    show = CONFIG["show"]
    u, v = np.array(winds).T
    now = (np.datetime64(when) - np.datetime64(when, "h")) / np.timedelta64(60, "m")
    return dict(
        site=site,
        when=when,
        clear=bool(sites.clear[k]),
        reading=float(best[sites.source[0], sites.source[1]]),
        noise=float(np.median(empty)),
        empty=empty.tolist(),
        planted=rows,
        wind=float(np.hypot(np.interp(now, [0, 1], u), np.interp(now, [0, 1], v))),
        signal=(100 * s[r - show : r + show, c - show : c + show]).round(2).tolist(),
    )


def answers(passes, rng):
    """A rate with a bar for each pass, from a log-flat belief before the look."""
    from year import Reader

    bars = json.loads((REPORTS / "ftm-near-ground/fits/winds.json").read_text())["bars"]
    hrrr = Winds(bars["fine"]["rule"])
    sizes = np.geomspace(*CONFIG["rates"])
    for p in passes:
        made, empty = np.array(p["planted"]), np.array(p["empty"])
        leaks = np.r_[made[:, 0], 0 * empty]
        reads = np.r_[made[:, 1], empty]
        reader = Reader(leaks, reads, np.full(len(reads), p["noise"]))
        winds = np.maximum(hrrr.draw(p["wind"], CONFIG["draws"], rng), CONFIG["calm"])
        # for each wind, how well each rate explains the reading
        faint = np.geomspace(1e-2, 300, 600)
        says = np.asarray(
            reader.law(reader.p, faint, max(p["reading"], 1e-3), p["noise"])
        )
        logs = np.interp(np.log(sizes * ASSUMED / winds[:, None]), np.log(faint), says)
        worth = np.exp(logs - logs.max())
        flat = rng.choice(worth.size, CONFIG["draws"], p=worth.ravel() / worth.sum())
        q = 1000 * sizes[flat % len(sizes)]
        p.update(
            seen=bool(p["reading"] > WATCH["line"] * p["noise"]),
            half=float(np.median(q)),
            likely=np.quantile(q, [0.05, 0.95]),
            below=float(np.mean(q < p["rate"])),
        )
        del p["planted"], p["empty"]
    return passes


def meter():
    """What flowed at each pass of Sentinel-2   [kg/h]."""
    d = pd.read_csv(REPORTS / "ftm-detection/data/satellites.csv", dtype={"test": str})
    d = d[(d.satellite == "Sentinel-2") & d.rate.notna()]
    d["day"] = d.time.str[:10]
    return {day: g for day, g in d.groupby("day")}


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    jobs = [
        (i, p["site"], p["when"], p["winds"])
        for i, p in enumerate(json.loads((HERE / "data/meter_winds.json").read_text()))
    ]
    passes, truth = run_jobs(one_pass, jobs), meter()
    for p in passes:
        g = truth[p["when"][:10]]
        p.update(rate=float(g.rate.median()), mast=float(g.wind.median()))
    passes = [p | dict(mast=None if np.isnan(p["mast"]) else p["mast"]) for p in passes]
    save(
        "meter",
        dict(teams=teams(rng), passes=answers(passes, rng), levels=CONFIG["levels"]),
    )
