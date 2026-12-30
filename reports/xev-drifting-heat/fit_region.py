"""The fits of tutorial 10.4: the hottest day of the year at the long stations of mainland Spain, with a climate that they share and a slow walk of each one."""

import json
from concurrent.futures import ThreadPoolExecutor

import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from region import (
    CONFIG as REGION,
    MODELS,
    climb,
    data,
    evidence,
    paths,
    pictures,
    ranges,
    ready,
    rows,
    settle,
    split,
    unpack,
)
from walk import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def shared_out(s, path, by, rng):
    """The year after the record: some stations are `by` degrees hotter than expected, and where that goes, for one station up to all of them, °C."""
    n = path.mean.shape[1] - 2
    keep = np.ones(n + 2)
    keep[1] = 0
    noise = np.r_[s.step**2, s.summer**2, np.full(n, s.own**2)]
    ahead = keep[:, None] * np.asarray(path.spread[-1]) * keep + np.diag(noise)
    see, scatter = np.asarray(rows(n)), np.asarray(GeneralizedExtremeValueDistribution(0.0, s.scale, s.shape).variance)
    scatter = np.broadcast_to(scatter, n)
    order, out = rng.permutation(n), []
    for k in range(1, n + 1):
        hot, rest = order[:k], order[k:]
        h = see[hot]
        gain = ahead @ h.T @ np.linalg.inv(h @ ahead @ h.T + np.diag(scatter[hot]))
        moves = gain @ np.full(k, by)
        out.append(
            [
                moves[0],
                moves[1],
                moves[2 + hot].mean(),
                moves[2 + rest].mean() if k < n else 0.0,
            ]
        )
    return np.array(out).tolist()


if __name__ == "__main__":
    where, years, y = data()
    names = where.name.tolist()
    out = dict(
        years=years.tolist(),
        names=names,
        since=CONFIG["since"],
        **{k: where[k].tolist() for k in ("lon", "lat", "altitude")},
        y=[[None if np.isnan(v) else float(v) for v in row] for row in y.T],
        models={},
    )
    with ThreadPoolExecutor(len(MODELS)) as pool:
        best = dict(zip(MODELS, pool.map(lambda m: climb(y, m), MODELS), strict=True))
    y_, seen, base = ready(y)
    for m, v in best.items():
        s = unpack(jnp.asarray(v))
        sites, change = settle(s, y_, seen, base, REGION["rounds"])
        out["models"][m] = dict(
            evidence=float(evidence(s, sites, y_, seen, base)),
            change=float(change[-1]),
            **{k: float(getattr(s, k)) for k in ("step", "summer", "own", "shape")},
        )
        print(m, {k: round(x, 3) for k, x in out["models"][m].items()})

        if m == "both":
            path = paths(s, sites, base)
            order = np.random.default_rng(CONFIG["seed"])
            out["hot"] = shared_out(s, path, CONFIG["hotter"], order)
            for k in (1, 5, 20, len(names)):
                print(
                    k,
                    "stations hotter: climate, weather, their own part, that of the others",
                    np.round(out["hot"][k - 1], 2),
                )
    out["hotter"] = CONFIG["hotter"]

    rng = np.random.default_rng(CONFIG["seed"])
    for m in ("both", "alone"):
        place, level, summer, sizes, scale = pictures(best[m], y, rng, CONFIG["seed"])
        out[m] = dict(
            place=ranges(place.transpose(0, 2, 1)),
            level=ranges(level.transpose(0, 2, 1)),
            settings=dict(
                zip(("step", "summer", "own", "shape"), ranges(sizes), strict=True)
            ),
            scale=ranges(scale),
        )
        wide = {
            k: float(np.mean([q[2] - q[1] for r in out[m][k] for q in r]))
            for k in ("place", "level")
        }
        out[m]["wide"] = wide
        print(m, out[m]["settings"], "mean width of the ranges", wide)
        if m == "alone":
            continue
        region, apart = split(place)
        start = int(np.flatnonzero(years == CONFIG["since"])[0])
        out["summers"], out["region"] = ranges(summer), ranges(region)
        out["rise"] = ranges(region[:, -1] - region[:, start])
        out["whole"] = ranges(region[:, -1] - region[:, 0])
        out["apart"] = ranges(apart.transpose(0, 2, 1))
        out["gone"] = ranges(apart[:, -1] - apart[:, 0])
        out["faster"] = (apart[:, -1] > apart[:, 0]).mean(0).tolist()
        print(
            "the region since",
            CONFIG["since"],
            out["rise"],
            "and since",
            years[0],
            out["whole"],
        )
    # does a station follow the others one to one? The slope of its maxima on climate and weather
    signal = np.array(out["region"])[:, 0] + np.array(out["summers"])[:, 0]
    out["follows"] = [
        float(np.polyfit(signal[ok], y[ok, i], 1)[0])
        for i, ok in enumerate(np.isfinite(y).T)
    ]
    for i in np.argsort([q[0] for q in out["gone"]]):
        print(
            names[i],
            np.round(out["gone"][i], 1),
            round(out["faster"][i], 2), "follows", round(out["follows"][i], 2),
            "scale",
            np.round(out["both"]["scale"][i][0], 2),
            "level",
            np.round(out["both"]["level"][i][-1], 1),
            np.round(out["alone"]["level"][i][-1], 1),
        )
    (HERE / "fits/region.json").write_text(json.dumps(out))
