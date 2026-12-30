"""A rate that nobody sees: a Gaussian process in the log-rate of València's wet days. The fit, the score on the hidden years, what made records look like, and what the hidden rate has to do with the lows. Writes `fits/cox.json`.

pixi run dvc repro reports/xev-valencia-hidden-rate/dvc.yaml:fit_cox
"""

import json
from itertools import pairwise

import jax
import numpy as np
from hidden import FITS, HERE, NUMBERS, day_by_day, made, one_path, posterior, record
from rain import (
    closeness,
    design,
    fit,
    lows,
    make,
    season,
    triple,
)
from scipy.special import logsumexp

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
DRIVERS = HERE.parent / "xev-valencia-rain-drivers"
NEAR = read_settings(DRIVERS / "fit.py")["near"]
NAMES = {"season": (False, "season"), "hawkes": (True, "season+children")}


def spreads(made, expected, there):
    """Variance of the counts over their mean in windows of so many days, for each made record (column), without the season."""
    out = []
    left = np.where(there[:, None], made - expected[:, None], 0.0)
    for days in CONFIG["windows"]:
        many = len(left) // days
        sums = left[: many * days].reshape(many, days, -1).sum(1)
        out.append((sums**2).sum(0) / expected[there].sum())
    return np.array(out)


def again(made, expected, there):
    """How much more often a wet day comes so many days after another one than the season says, for each made record."""
    out, wet = [], made & there[:, None]
    for lag in range(1, CONFIG["lags"] + 1):
        both = there[lag:] & there[:-lag]
        pairs = (wet[lag:] & wet[:-lag])[both].sum(0)
        out.append(pairs / (expected[lag:] * expected[:-lag])[both].sum())
    return np.array(out)


def busiest(made, there):
    """The wet days of the busiest month of each made record, and how many months of a calendar of 30 days have at least so many."""
    days = CONFIG["month"]
    wet = made & there[:, None]
    sums = np.cumsum(np.pad(wet, ((1, 0), (0, 0))).astype(np.int32), 0)
    many = len(wet) // days
    blocks = wet[: many * days].reshape(many, days, -1).sum(1)
    return dict(
        most=(sums[days:] - sums[:-days]).max(0),
        **{f"from {k}": (blocks >= k).sum(0) for k in CONFIG["busy"]},
    )


def thin(numbers, many):
    some = np.linspace(0, len(numbers["level"]) - 1, many).astype(int)
    return {k: v[some] for k, v in numbers.items()}


def hidden_score(numbers, waves, wet, there, late):
    """The log-probability of the hidden years, day by day, averaged over the draws of the seen years."""
    some, each = thin(numbers, CONFIG["scored"]), []
    for i in range(CONFIG["scored"]):
        args = (some[k][i] for k in NUMBERS)
        each.append(float(day_by_day(*args, waves, wet, there)[0][late].sum()))
    return float(logsumexp(each) - np.log(len(each)))


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    rain, wet, there, late = record()
    days, waves = rain.index, season(rain.index)
    kinds = dict(  # the whole record, the seen years only, and those with a Poisson count a day
        whole=(False,), early=(True,), poisson=(True, True)
    )
    done = run_jobs(posterior, list(kinds.values()), cores=CONFIG["cores"])
    fits = dict(zip(kinds, done, strict=True))
    numbers = fits["whole"]["numbers"]
    print({k: triple(numbers[k]) for k in ("level", "spread", "memory")}, flush=True)

    # the hidden years, against the rates of 16.4
    before = json.loads((DRIVERS / "fits/fit.json").read_text())["models"]
    still = before["constant"]["hidden"]
    scores = {k: v["hidden"] - still for k, v in before.items()}
    # both with the chance of a wet day: only the fit of "poisson" takes a day for a count
    for name in ("early", "poisson"):
        found = hidden_score(fits[name]["numbers"], waves, wet, there, late)
        scores["cox" if name == "early" else "cox, poisson"] = found - still
    print(scores, flush=True)

    # made records of the season, of the Hawkes process of 16.4 and of the hidden rate
    x = design("season", days)
    calm = fit("season", x, wet, there, children=False)
    expected = -np.expm1(-np.exp(x @ calm.peak))
    records = {
        name: make(fit("season", x, wet, there, children), x, CONFIG["copies"], rng)
        for name, (children, _) in NAMES.items()
    }
    records["cox"] = made(thin(numbers, CONFIG["copies"]), waves, rng)
    came = wet[:, None] > 0
    looks = dict(record=dict())
    for name, copies in [("record", came), *records.items()]:
        month = busiest(copies, there)
        full = dict(
            wet=(copies & there[:, None]).sum(0),
            after=(copies[1:] & copies[:-1] & (there[1:] & there[:-1])[:, None]).sum(0),
            **month,
        )
        looks[name] = dict(
            spread=[triple(v) for v in spreads(copies, expected, there)],
            again=[triple(v) for v in again(copies, expected, there)],
            **{k: triple(v) for k, v in full.items()},
        )
        print(name, {k: v for k, v in looks[name].items()}, flush=True)

    # the hidden rate of every day
    draws, keys = (
        thin(numbers, CONFIG["paths"]),
        jax.random.split(jax.random.key(CONFIG["seed"]), CONFIG["paths"]),
    )
    log_rate = np.array(
        [
            one_path(key, *(draws[k][i] for k in NUMBERS), waves, wet, there)
            for i, key in enumerate(keys)
        ]
    )
    chance = -np.expm1(-np.exp(log_rate))
    middle, low, high = np.quantile(chance, (0.5, 0.05, 0.95), axis=0)
    mean = chance.mean(0)
    drier = {f"below {p}": float((mean < p).mean()) for p in (0.001, 0.01)}
    sizes = np.quantile(chance, (0.5, 0.9, 0.97, 0.99), axis=1).mean(1)

    # the lows, which this model has never seen, on dry days
    place = json.loads((DRIVERS / "fits/fit.json").read_text())["place"]
    near = closeness(lows(), days, place["lat"], place["lon"], place["width"]) > NEAR
    dry = there & (wet == 0)
    shown = mean / expected  # against the season, so that autumn doesn't count twice
    cuts = [0, *np.quantile(shown[dry], CONFIG["groups"]), np.inf]
    groups = []
    for a, b in pairwise(cuts):
        inside = dry & (shown >= a) & (shown < b)
        groups.append(
            dict(
                days=int(inside.sum()),
                low=float(near[inside].mean()),
                chance=float(mean[inside].mean()),
            )
        )
    print(groups, sizes, drier)
    (FITS / "cox.json").write_text(
        json.dumps(
            dict(
                numbers={k: triple(numbers[k]) for k in ("level", "spread", "memory")},
                early={
                    k: triple(fits["early"]["numbers"][k])
                    for k in ("level", "spread", "memory")
                },
                peak=fits["whole"]["peak"],
                worth={k: v["worth"] for k, v in fits.items()},
                waves=numbers["waves"].mean(0).tolist(),
                scores=scores,
                looks=looks,
                windows=CONFIG["windows"],
                groups=groups,
                low=float(near[dry].mean()),
                sizes=sizes.tolist(),
                season=expected.tolist(),
                daily=dict(
                    middle=middle.tolist(),
                    low=low.tolist(),
                    high=high.tolist(),
                    mean=mean.tolist(),
                ),
            )
        )
    )
