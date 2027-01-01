"""The numbers of tutorial 25.1: curves through real releases of a known rate."""

import itertools
import json

import numpy as np
import pandas as pd
from curves import HERE, SHAPES, Curve, band, log_score, share
from scipy.optimize import brentq, minimize
from scipy.special import expit

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def releases(name):
    """The passes of one test over an open valve, and those over a closed one."""
    which = CONFIG["aircraft"][name]
    table = pd.read_csv(HERE / "data/releases.csv", dtype={"test": str})
    table = table[
        (table.test == which["test"]) & (table.aircraft == which["aircraft"])
    ].reset_index(drop=True)
    return table[table.rate > CONFIG["blank"]], table[table.rate <= CONFIG["blank"]]


def left_out(rate, seen, chance):
    """The mean log-score of each pass, forecast from all passes at other rates. A rate
    was often held for several passes, so those go out together."""
    groups = np.round(rate, 1)
    out = np.zeros(len(rate))
    for g in np.unique(groups):
        here = groups == g
        out[here] = log_score(chance(rate[~here], seen[~here], rate[here]), seen[here])
    return float(out.mean())


def by_shape(shape):
    def chance(rate, seen, new):
        c = Curve(np.log(rate), seen, shape=shape)
        return c.chance(c.peak(), np.log(new))[0]

    return chance


def plain(rate, seen):
    """A logistic curve in the rate itself, not in its log: (half-point, slope)."""
    loss = lambda q: np.logaddexp(
        0, -np.where(seen, 1, -1) * np.exp(q[1]) * (rate - q[0])
    ).sum()
    share, slope = CONFIG["plain"]
    start = [np.median(rate) * share, slope]
    return minimize(loss, start, method="Nelder-Mead").x


def plain_chance(rate, seen, new):
    half, log_slope = plain(rate, seen)
    return expit(np.exp(log_slope) * (new - half))


def same_chance(rate, seen, new):
    """The share that was seen, whatever the rate."""
    return np.full(np.shape(new), seen.mean())


def line(rate, seen):
    """The hard limit with the fewest mistakes, and how many it makes."""
    tries = np.r_[0, np.sort(rate)]
    wrong = [(seen != (rate > t)).sum() for t in tries]
    return float(tries[int(np.argmin(wrong))]), int(min(wrong))


def line_chance(rate, seen, new):
    """A hard limit that owns up to the share of mistakes it made."""
    limit, wrong = line(rate, seen)
    slip = (wrong + 1) / (len(rate) + 2)
    return np.where(new > limit, 1 - slip, slip)


def curve(rate, seen, shape, grid, rng):
    c = Curve(np.log(rate), seen, shape=shape)
    q, worth = c.draws(rng)
    peak = c.peak()
    p = c.chance(q, np.log(grid))
    shares = np.array(CONFIG["shares"])
    # where the curve reaches each share
    at = np.array(
        [
            brentq(lambda u, s=s: SHAPES[shape][0](u) - s, *CONFIG["bracket"])
            for s in shares
        ]
    )
    sizes = np.exp(q[:, :1] + at / np.exp(q[:, 1:]))
    tiny = c.chance(q, np.log([CONFIG["tiny"]]))[:, 0]
    return dict(
        peak=c.chance(peak, np.log(grid))[0].tolist(),
        half=float(np.exp(peak[0])),
        slope=float(np.exp(peak[1])),
        slope_band=band(np.exp(q[:, 1])),
        band=[
            {k: float(v) for k, v in band(p[:, j]).items()} for j in range(len(grid))
        ],
        reaches=[
            dict(
                share=float(s),
                best=float(np.exp(peak[0] + at[j] / np.exp(peak[1]))),
                **band(sizes[:, j]),
            )
            for j, s in enumerate(shares)
        ],
        tiny=dict(
            best=float(c.chance(peak, np.log([CONFIG["tiny"]]))[0, 0]), **band(tiny)
        ),
        fit=float(c.pointwise(peak).sum()),
        best_fit_has_slope=float(np.exp(c.peak(prior=False)[1])),
        left_out=left_out(rate, seen, by_shape(shape)),
        worth=worth,
    )


def bins(rate, seen):
    edges = CONFIG["bins"]
    out = []
    for low, high in itertools.pairwise(edges):
        here = (rate > low) & (rate <= high)
        if n := int(here.sum()):
            k = int(seen[here].sum())
            out.append(
                dict(low=low, high=high, passes=n, seen=k, band=share(k, n))
                | dict(middle=float(np.exp(np.log(rate[here]).mean())))
            )
    if sum(b["passes"] for b in out) < len(rate):
        raise ValueError("a pass lies outside of the bins")
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    low, high, many = CONFIG["grid"]
    grid = 10 ** np.linspace(low, high, many)
    out = dict(grid=grid.tolist(), aircraft={})
    for name in CONFIG["aircraft"]:
        open_, shut = releases(name)
        rate, seen = open_.rate.to_numpy(), open_.seen.to_numpy(bool)
        half, log_slope = plain(rate, seen)
        limit, wrong = line(rate, seen)
        out["aircraft"][name] = dict(
            rate=rate.round(3).tolist(),
            seen=seen.astype(int).tolist(),
            blanks=len(shut),
            false=int(shut.seen.sum()),
            bins=bins(rate, seen),
            shapes={s: curve(rate, seen, s, grid, rng) for s in SHAPES},
            plain=dict(
                half=float(half),
                peak=plain_chance(rate, seen, grid).tolist(),
                nothing=float(plain_chance(rate, seen, 0.0)),
                tiny=float(plain_chance(rate, seen, CONFIG["tiny"])),
                left_out=left_out(rate, seen, plain_chance),
            ),
            line=dict(
                limit=limit, wrong=wrong, left_out=left_out(rate, seen, line_chance)
            ),
            largest_missed=float(rate[~seen].max()),
            smallest_seen=float(rate[seen].min()),
            constant=left_out(rate, seen, same_chance),
        )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/curves.json").write_text(json.dumps(out, allow_nan=False))
    for name, a in out["aircraft"].items():
        print(name, len(a["rate"]), a["blanks"], a["false"], a["line"], a["constant"])
        print(
            "   plain", {k: round(v, 4) for k, v in a["plain"].items() if k != "peak"}
        )
        print("   ", a["smallest_seen"], a["largest_missed"])
        for s, c in a["shapes"].items():
            reach = [
                [round(r[k], 1) for k in ("best", "low", "high")] for r in c["reaches"]
            ]
            print(
                "   ",
                s,
                round(c["left_out"], 4),
                reach,
                c["tiny"],
                c["best_fit_has_slope"],
            )
