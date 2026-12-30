"""The fits of tutorial 20.3: what a satellite's schedule and the clouds let through.

pixi run dvc repro reports/xev-permian-looks/dvc.yaml:fit_schedule
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from chain import CONFIG as CHAIN
from chain import described, fitted, loglik
from looks import HERE, all_looks, between, panel
from pyrox_xtreme.point_processes.operators import (
    HomogeneousPoissonProcess,
    ScheduleRetention,
    ThinningProcess,
)
from scipy import stats

from geobench.tutorials.settings import read_settings

CONFIG = read_settings(__file__)
YEAR = float((pd.Timestamp(CONFIG["until"]) - pd.Timestamp(CONFIG["since"])).days)


def flights(rows):
    """The days since the start of the year, and the share of the sky that was cloudy."""
    when = (
        pd.to_datetime([r[0] for r in rows]) - pd.Timestamp(CONFIG["since"])
    ).total_seconds() / 86400
    return np.asarray(when), np.array([r[1] for r in rows]) / 100


def together(a, b):
    """Two satellites on one clock. On a day when both fly, the clearer of the two counts:
    their clouds are nearly the same, so the two are one look."""
    days, cloud = np.r_[a[0], b[0]], np.r_[a[1], b[1]]
    whole = np.floor(days).astype(int)
    keep = [
        min(np.nonzero(whole == d)[0], key=lambda i: cloud[i]) for d in np.unique(whole)
    ]
    return days[keep], cloud[keep]


def coverage(schedule, lengths):
    """The share of the events of each length   [days] that are seen, over their start."""
    days, cloud = schedule
    out = []
    for d in lengths:
        seen = ScheduleRetention(days, cloud, d)
        # the chance is constant between its jumps, so the mean is a sum over pieces
        cuts = np.unique(np.clip(np.r_[0.0, seen.breakpoints(), YEAR], 0.0, YEAR))
        middle = 0.5 * (cuts[1:] + cuts[:-1])
        out.append(float(np.diff(cuts) @ np.asarray(seen(jnp.asarray(middle)))) / YEAR)
    return np.array(out)


def spells(schedule, mean):
    """Spells of random length with this mean: the share seen, and the mean of those seen."""
    n = CONFIG["quantiles"]
    lengths = stats.expon.ppf((np.arange(n) + 0.5) / n, scale=mean)
    seen = coverage(schedule, lengths)
    return [float(seen.mean()), float(seen @ lengths / seen.sum())]


def made_years(schedule, rng):
    """Made years of events with a known rate: counted, and corrected for the schedule."""
    o = CONFIG["made"]
    days, cloud = schedule
    seen = ScheduleRetention(days, cloud, o["length"])
    counted, corrected = [], []
    for _ in range(o["years"]):
        start = rng.uniform(0, YEAR, rng.poisson(o["rate"] * YEAR))
        clear = rng.random(len(days)) > cloud
        first = np.array(
            [days[clear & (days >= t) & (days <= t + o["length"])][:1] for t in start],
            dtype=object,
        )
        times = np.sort(np.array([f[0] for f in first if len(f)]))
        counted.append(len(times) / YEAR)

        def loss(rate, times=jnp.asarray(times)):
            process = ThinningProcess(HomogeneousPoissonProcess(rate, YEAR), seen)
            return -process.log_prob(times, jnp.ones(len(times), bool))

        # the likelihood of a rate has its top where the slope is zero: n / rate = what is let through
        slope = float(jax.grad(loss)(o["rate"]))
        through = slope + len(times) / o["rate"]
        corrected.append(len(times) / through)
    return dict(counted=between(counted), corrected=between(corrected), **o)


def fewer_looks(table, every):
    """The looks left when a source is looked at no more than once in so many days."""
    kept = []
    for _, mine in table.groupby("source"):
        last = -np.inf
        for i, day in zip(mine.index, mine.days):
            if day - last >= every:
                kept.append(i)
                last = day
    table = table.loc[kept]
    table = table[table.groupby("source").seen.transform("any")].copy()
    table["source"] = table.groupby("source").ngroup()
    return table.sort_values(["source", "when"], ignore_index=True)


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    raw = json.loads((HERE / "data/overpasses.json").read_text())
    one, two = flights(raw["sentinel2"]), flights(raw["landsat"])
    both = together(one, two)
    schedules = {"sentinel2": one, "both": both}
    lengths = np.geomspace(*CONFIG["lengths"])
    kinds = json.loads((HERE / "fits/kinds.json").read_text())["fit"]
    means = {"short": kinds["spell"][1][1], "long": kinds["spell"][0][1]}

    # are clouds of one flight like those of the next, and like those of the other satellite?
    same = [
        (c, two[1][np.floor(two[0]) == np.floor(d)][0])
        for d, c in zip(*one)
        if (np.floor(two[0]) == np.floor(d)).any()
    ]
    # the law of all leaks from 20.1, and a sensor that sees only large ones
    law = json.loads((HERE / "fits/pairs.json").read_text())["seen"]["hiding"]["law"]
    (m1, p1), (m2, p2) = CONFIG["satellite"]
    blur = (np.log(m2) - np.log(m1)) / (stats.norm.ppf(p2) - stats.norm.ppf(p1))
    half = np.log(m1) - stats.norm.ppf(p1) * blur
    sd = np.exp(law["spread"][1])
    faint = float(stats.norm.cdf((law["mu"][1] - half) / np.hypot(sd, blur)))

    table = all_looks()
    left = []
    for every in CONFIG["every"]:
        few = fewer_looks(table, every)
        looks = panel(few)
        S, found = len(looks.days), []
        for _ in range(
            CONFIG["redrawn"]
        ):  # sources drawn again, each with all of its looks
            said = described(
                fitted(
                    looks, CHAIN["kinds"], use=rng.multinomial(S, np.full(S, 1 / S))
                )[0]
            )
            order = np.argsort(-said["spell"])  # the kind with the long spells first
            found.append([said["on"][order], 24 * said["spell"][order]])
        found = np.array(found)
        runs = looks.seen & ~np.c_[np.zeros(len(looks.seen), bool), looks.seen[:, :-1]]
        guessed = []
        usual = CHAIN["priors"]["pace"]
        for hours in CONFIG["guesses"]:
            CHAIN["priors"]["pace"] = [float(np.log(24 / hours)), usual[1]]
            jax.clear_caches()  # the compiled fits hold the old guess
            q, _ = fitted(looks, CHAIN["kinds"], seeds=range(CONFIG["starts"]))
            said = described(q)
            order = np.argsort(-said["spell"])
            guessed.append(
                dict(
                    guess=hours,
                    on=said["on"][order].tolist(),
                    hours=(24 * said["spell"][order]).tolist(),
                    loglik=float(loglik(q, looks).sum()),
                )
            )
        CHAIN["priors"]["pace"] = usual
        jax.clear_caches()
        left.append(
            dict(
                every=every,
                looks=len(few),
                sources=len(looks.days),
                per_look=float(few.seen.mean()),
                runs=float(runs.sum() / len(looks.days)),
                duty=between(found[:, 0]),
                hours=between(found[:, 1]),
                guessed=guessed,
            )
        )
        print(left[-1], flush=True)
    fit = dict(
        flights={
            k: dict(
                days=np.round(d, 3).tolist(),
                cloud=np.round(c, 3).tolist(),
                mean_cloud=float(c.mean()),
                gap=float(np.median(np.diff(d))),
                longest=float(np.diff(d).max()),
                # the longest time without a sky that is mostly clear
                blind=float(np.diff(d[c < CONFIG["clear"]]).max()),
            )
            for k, (d, c) in (schedules | {"landsat": two}).items()
        },
        clouds=dict(
            next=[float(np.corrcoef(c[1:], c[:-1])[0, 1]) for c in (one[1], two[1])],
            same=float(np.corrcoef(np.array(same).T)[0, 1]),
            days=len(same),
        ),
        lengths=lengths.round(4).tolist(),
        coverage={
            k: coverage(s, lengths).round(5).tolist() for k, s in schedules.items()
        },
        no_clouds={
            k: coverage((s[0], 0 * s[1]), lengths).round(5).tolist()
            for k, s in schedules.items()
        },
        means=means,
        spells={
            k: {n: spells(s, m) for n, m in means.items()} for k, s in schedules.items()
        },
        faint=faint,
        satellite=dict(half=float(np.exp(half)), blur=float(blur)),
        made=made_years(one, rng),
        left=left,
    )
    (HERE / "fits/schedule.json").write_text(json.dumps(fit))
    for k, v in fit.items():
        if k not in ("flights", "lengths", "coverage", "no_clouds", "left"):
            print(k, v)
    print(
        {
            k: {a: b for a, b in v.items() if a not in ("days", "cloud")}
            for k, v in fit["flights"].items()
        }
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
