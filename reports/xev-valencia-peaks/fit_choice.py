"""Tutorial 5.2: what the storms above each line say, whether a bend in the plot is chance, and what each rule chooses. Writes `fits/choice.json`."""

import json

import numpy as np
from choice import CONFIG as RULES, LINES, ask, chance_of_misfit
from peaks import CONFIG as SHARED, HERE, line_of, posterior, rain, storms, three, weigh
from pyrox_xtreme.primitives import gpd_icdf

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def swept(days):
    """For each line: how many storms, how much further they go with the range of that mean, the shape, and the scale brought back to zero, σ − ξ u, which should stay where it is."""
    grid, out = posterior(CONFIG), []
    scale, shape = grid.cells["scale"], grid.cells["shape"]
    for u in np.arange(*CONFIG["sweep"]):
        e = storms(days, u)[0] - u
        w = weigh(grid, e)
        off = CONFIG["errors"] * e.std(ddof=1) / np.sqrt(len(e))
        out.append(
            dict(
                line=float(u),
                many=len(e),
                mean=[float(e.mean() + k * off) for k in (0, -1, 1)],
                shape=three(shape, w),
                scale=three(scale - shape * u, w),
            )
        )
    return out


def mean_excess(peaks, lines):
    """The mean of what is above each line, NaN when fewer than three storms are."""
    order = np.sort(peaks)
    first = np.searchsorted(order, lines, side="right")
    left = len(order) - first
    total = np.append(np.cumsum(order[::-1])[::-1], 0.0)[first]
    return np.where(left > 2, total / np.maximum(left, 1) - lines, np.nan)


def made(days, u, rng):
    """Records from the law that was fitted at one line, and the plot of each: the range of their curves, and a few to look at."""
    peaks = storms(days, u)[0]
    grid = posterior(CONFIG)
    w = weigh(grid, peaks - u)
    lines = np.arange(np.ceil(u), CONFIG["sweep"][1], CONFIG["sweep"][2])
    pick = rng.choice(len(w), CONFIG["records"], p=w)
    scale, shape = grid.cells["scale"][pick], grid.cells["shape"][pick]
    many = rng.poisson(len(peaks), CONFIG["records"])
    each = np.repeat(np.arange(len(many)), many)
    drawn = u + np.asarray(
        gpd_icdf(rng.uniform(size=len(each)), scale[each], shape[each])
    )
    records = np.split(drawn, np.cumsum(many)[:-1])
    curves = np.array([mean_excess(r, lines) for r in records])
    ends = (1 - SHARED["inside"]) / 2
    seen = mean_excess(peaks, lines)
    below = np.nanmean(curves < seen, 0)
    # how often a made-up curve goes as far to one side as the real one does, at its farthest
    share = np.argsort(np.argsort(np.nan_to_num(curves, nan=np.inf), 0), 0) / len(
        curves
    )
    return dict(
        line=float(u),
        lines=lines.tolist(),
        seen=seen.tolist(),
        low=np.nanquantile(curves, ends, 0).tolist(),
        high=np.nanquantile(curves, 1 - ends, 0).tolist(),
        middle=np.nanmedian(curves, 0).tolist(),
        examples=np.where(
            np.isfinite(curves[: CONFIG["shown"]]), curves[: CONFIG["shown"]], 0
        ).tolist(),
        lowest=float(below.min()),
        as_low=float((share.min(1) <= below.min()).mean()),
    )


if __name__ == "__main__":
    days, rng = rain(), np.random.default_rng(CONFIG["seed"])
    shapes = RULES["misfit"]["shapes"]
    ends = run_jobs(
        chance_of_misfit, [(s, i) for i, s in enumerate(shapes)], cores=CONFIG["cores"]
    )
    table = dict(shapes=[r["shape"] for r in ends], ends=[r["end"] for r in ends])
    found = ask([storms(days, u)[0] for u in LINES], table)
    out = dict(
        line=line_of(days),
        sweep=swept(days),
        made=[made(days, u, rng) for u in CONFIG["from"]],
        table=table,
        lines=LINES.tolist(),
        **found,
    )
    (HERE / "fits/choice.json").write_text(json.dumps(out, indent=1))
    for r in out["sweep"][::5]:
        print(
            r["line"],
            r["many"],
            np.round(r["mean"], 1),
            np.round(r["shape"], 2),
            np.round(r["scale"], 1),
        )
    for m in out["made"]:
        print("from", m["line"], "lowest share", m["lowest"], "as low", m["as_low"])
        print(
            [
                (a, round(s), round(lo), round(hi))
                for a, s, lo, hi in list(
                    zip(m["lines"], m["seen"], m["low"], m["high"], strict=True)
                )[::8]
            ]
        )
    for u, r, p in zip(LINES, found["rows"], found["weight"], strict=True):
        print(
            u,
            r["many"],
            np.round(r["level"]),
            np.round(r["shape"], 2),
            round(r["misfit"], 2),
            r["fits"],
            round(p, 3),
        )
    print(table, found["chosen"], {k: np.round(v) for k, v in found["told"].items()})
