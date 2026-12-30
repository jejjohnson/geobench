"""The same six crossings over other pieces of the ocean, where the real sill is known."""

import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from model import (
    FIRST,
    HERE,
    LAST,
    LOW,
    NX,
    SMOOTH,
    Rule,
    fit,
    floor,
    readings,
    sill,
    steps,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DRAWS, SEED = CONFIG["draws"], CONFIG["seed"]


def ask(depth):
    """The sill, and the shallowest place on the straight line through the middle, from the first crossing to the last."""
    return sill(depth)[0], depth[FIRST : LAST + 1, NX // 2].min()


def crps(draws, truth):
    """E|h - truth| - ½ E|h - h'|, m."""
    h, n = np.sort(draws), len(draws)
    return (
        np.abs(h - truth).mean() - ((2 * np.arange(1, n + 1) - n - 1) * h).sum() / n**2
    )


def row(name, draws, truth):
    low, middle, high = np.percentile(draws, [2.5, 50, 97.5])
    return {
        f"{name}_low": low,
        f"{name}_middle": middle,
        f"{name}_high": high,
        f"{name}_mean": draws.mean(),
        f"{name}_crps": crps(draws, truth),
        f"{name}_rank": (draws < truth).mean(),
    }


def one(k):
    data = floor()
    depth, step = data["depth"][k], steps(data["south"][k])
    y, mean = readings(depth)
    truth = ask(depth)
    out = dict(
        box=k,
        west=data["west"][k],
        south=data["south"][k],
        share=data["share"][k],
        truth=truth[0],
        line_truth=truth[1],
    )

    def rows(name, maps):
        both = np.array([ask(f) for f in maps]).T
        return row(name, both[0], truth[0]) | row(f"{name}_line", both[1], truth[1])

    for name, nu in SMOOTH.items():
        rng = np.random.default_rng([SEED, k])
        theta, value, _ = fit(y, step, nu)
        rule = Rule(theta, step, nu)
        out |= rows(name, (mean + rule.sample(y, rng) for _ in range(DRAWS)))
        best = mean + rule.best(y)
        out[f"{name}_best"], out[f"{name}_line_best"] = ask(best)
        out |= {f"{name}_score": value, f"{name}_lost": rule.lost} | {
            f"{name}_{s}": v for s, v in theta.items()
        }
        bars = rule.bars()
        out[f"{name}_inside"] = float(np.mean(np.abs(best - depth) < 2 * bars))
        if name == "3/2":
            out |= rows(
                "alone",
                (best + bars * rng.normal(size=best.shape) for _ in range(DRAWS)),
            )
    return out


def scores(table, line=""):
    """Typical error, mean error and coverage for every way, with the standard error of the mean error."""
    out, truth = {}, table[f"{line}truth"]
    ways = {"best guess": (f"3/2_{line}best", None)} | {
        n: (f"{n}_{line}mean", f"{n}_{line}") for n in ("alone", *SMOOTH)
    }
    for way, (guess, draws) in ways.items():
        miss = table[guess] - truth
        out[way] = dict(
            rms=np.sqrt((miss**2).mean()),
            mean=miss.mean(),
            mean_se=miss.std(ddof=1) / np.sqrt(len(miss)),
            median=miss.abs().median(),
        )
        out[way]["crps"] = (
            miss.abs().mean() if draws is None else table[f"{draws}crps"].mean()
        )
        if draws:
            out[way]["inside"] = int(
                (
                    (table[f"{draws}low"] <= truth) & (truth <= table[f"{draws}high"])
                ).sum()
            )
            out[way]["width"] = (table[f"{draws}high"] - table[f"{draws}low"]).median()
    return {way: {k: float(v) for k, v in s.items()} for way, s in out.items()}


if __name__ == "__main__":
    with Pool(4) as pool:  # box 0 is the Samoan Passage, which is not in the test
        table = pd.DataFrame(pool.map(one, range(1, len(floor()["west"])), chunksize=1))
    out = dict(boxes=len(table), sill=scores(table), line=scores(table, "line_"))
    (HERE / "fits").mkdir(exist_ok=True)
    table.round(4).to_csv(HERE / "fits/boxes.csv", index=False)
    (HERE / "fits/boxes.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
