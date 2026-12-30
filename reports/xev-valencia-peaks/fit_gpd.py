"""Tutorial 5.1: the law of the excess, why there is only one, and how it does on storms it has not seen. Writes `fits/gpd.json`."""

import json

import numpy as np
from peaks import (
    CONFIG as SHARED,
)
from peaks import (
    HERE,
    YEARS,
    best,
    line_of,
    posterior,
    rain,
    storms,
    three,
    weigh,
)
from pyrox_xtreme.primitives import gpd_icdf, gpd_survival
from scipy import stats

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
# laws whose tail is known, and the shape that theory gives for a line that goes up for ever
PARENTS = dict(
    uniform=(stats.uniform(), -1.0),
    normal=(stats.norm(), 0.0),
    exponential=(stats.expon(), 0.0),
    lognormal=(stats.lognorm(CONFIG["lognormal"]), 0.0),
    student=(stats.t(CONFIG["student"]), 1 / CONFIG["student"]),
)


def parent_tails():
    """The excess of each parent over a line that a share of its values passes: its chance to pass multiples of its mean, and the closest generalised Pareto law."""
    p = (np.arange(CONFIG["quantiles"]) + 0.5) / CONFIG["quantiles"]
    at = np.linspace(0, CONFIG["reach"], CONFIG["points"])
    out = {}
    for name, (law, limit) in PARENTS.items():
        rows = []
        for share in CONFIG["parent_shares"]:
            u = law.isf(share)
            excess = law.isf(share * p) - u
            scale, shape, _ = best(excess)
            mean = float(excess.mean())
            rows.append(
                dict(
                    share=share,
                    shape=shape,
                    scale=scale / mean,
                    passed=(law.sf(u + at * mean) / share).tolist(),
                )
            )
        out[name] = dict(limit=limit, rows=rows)
    return dict(at=at.tolist(), laws=out)


def raised(peaks, u, cells, w):
    """The excess over higher lines, and what the law at the first line says about it without another fit."""
    scale, shape = cells["scale"], cells["shape"]
    out = []
    for v in CONFIG["lines"]:
        over = peaks[peaks > v] - v
        moved = scale + shape * (v - u)
        ok = moved > 0
        there = w * np.asarray(gpd_survival(v - u, scale, shape))
        out.append(
            dict(
                line=v,
                many=len(over),
                mean=float(over.mean()),
                scale=three(moved, w),
                said_mean=three(moved[ok] / (1 - shape[ok]), (w * ok)[ok]),
                said_many=float(there.sum() * len(peaks)),
            )
        )
    return out


def rivals(peaks, place, u):
    """Laws for the excess, each fitted by its likelihood without the storms of some years in a row, and scored on them."""
    year = SHARED["years"][0] + place / 365.25
    block = ((year - SHARED["years"][0]) // CONFIG["together"]).astype(int)
    excess = peaks - u
    laws = dict(
        gpd=stats.genpareto,
        exponential=stats.expon,
        gamma=stats.gamma,
        weibull=stats.weibull_min,
        lognormal=stats.lognorm,
    )
    score = {}
    for name, law in laws.items():
        parts = np.empty(len(excess))
        for b in np.unique(block):
            hidden = block == b
            seen = excess[~hidden]
            if name == "gpd":
                sigma, xi, _ = best(seen)
                fit = (xi, 0, sigma)
            else:
                fit = law.fit(seen, floc=0)
            parts[hidden] = law.logpdf(excess[hidden], *fit)
        full = best(excess)[1::-1] if name == "gpd" else law.fit(excess, floc=0)
        fitted = law(full[0], 0, full[1]) if name == "gpd" else law(*full)
        score[name] = dict(
            parts=parts,
            beyond=[float(len(excess) * fitted.sf(v - u)) for v in CONFIG["high"]],
        )
    first = score["gpd"]["parts"]
    out = {}
    for name, s in score.items():
        off = np.bincount(block, s["parts"] - first)
        out[name] = dict(
            behind=float(off.sum()),
            spread=float(off.std(ddof=1) * np.sqrt(len(off))),
            beyond=s["beyond"],
        )
    seen = [int((peaks > v).sum()) for v in CONFIG["high"]]
    return dict(blocks=int(block.max() + 1), laws=out, high=CONFIG["high"], seen=seen)


def straight(excess, cells, w, rng):
    """Each excess against what two laws say it should be, with the range of made-up records."""
    n = len(excess)
    p = (np.arange(n) + 0.5) / n
    sigma, xi, _ = best(excess)
    out = dict(seen=np.sort(excess).tolist())
    many = CONFIG["records"]
    pick = rng.choice(len(w), many, p=w)
    for name, (s, x) in dict(gpd=(sigma, xi), exponential=(excess.mean(), 0.0)).items():
        out[name] = np.asarray(gpd_icdf(p, s, x)).tolist()
        # a law of the posterior for each made-up record
        ss, xs = (
            (cells["scale"][pick], cells["shape"][pick])
            if name == "gpd"
            else (excess.mean() * n / rng.gamma(n, size=many), np.zeros(many))
        )
        u = np.sort(rng.uniform(size=(many, n)), 1)
        made = np.asarray(gpd_icdf(u, ss[:, None], xs[:, None]))
        ends = (1 - SHARED["inside"]) / 2
        out[name + "_ends"] = np.quantile(made, [ends, 1 - ends], 0).tolist()
    return out


if __name__ == "__main__":
    days, rng = rain(), np.random.default_rng(CONFIG["seed"])
    u = line_of(days)
    peaks, place = storms(days, u)
    excess = peaks - u
    grid = posterior()
    w = weigh(grid, excess)
    cells = grid.cells
    mean = cells["scale"] / np.where(cells["shape"] < 1, 1 - cells["shape"], np.nan)
    every = days.values[np.isfinite(days.values) & (days.values > u)] - u
    ww = weigh(grid, every)
    joint = np.cov(np.array([cells["scale"], cells["shape"]]), aweights=w)
    high = np.asarray(CONFIG["high"], float)
    pick = np.random.default_rng(CONFIG["seed"] + 1).choice(
        len(w), CONFIG["drawn"], p=w
    )
    out = dict(
        line=u,
        peaks=peaks.tolist(),
        place=place.tolist(),
        years=YEARS,
        mean=float(excess.mean()),
        best=best(excess),
        exponential=float(-len(excess) * (np.log(excess.mean()) + 1)),
        posterior=dict(
            scale=three(cells["scale"], w),
            shape=three(cells["shape"], w),
            mean=three(mean, w),
        ),
        positive=float(w[cells["shape"] > 0].sum()),
        days=dict(
            many=len(every),
            scale=three(cells["scale"], ww),
            shape=three(cells["shape"], ww),
        ),
        draws=dict(
            scale=cells["scale"][pick].tolist(), shape=cells["shape"][pick].tolist()
        ),
        together=float(joint[0, 1] / np.sqrt(joint[0, 0] * joint[1, 1])),
        beyond={
            f"{v:g}": three(
                len(excess)
                * np.asarray(gpd_survival(v - u, cells["scale"], cells["shape"])),
                w,
            )
            for v in high
        },
        raised=raised(peaks, u, cells, w),
        parents=parent_tails(),
        rivals=rivals(peaks, place, u),
        straight=straight(excess, cells, w, rng),
    )
    (HERE / "fits/gpd.json").write_text(json.dumps(out, indent=1))
    show = {
        k: v
        for k, v in out.items()
        if k not in ("peaks", "place", "parents", "straight", "raised", "draws")
    }
    print(json.dumps(show, indent=1))
    for r in out["raised"]:
        print({k: np.round(v, 1).tolist() for k, v in r.items()})
    for k, v in out["parents"]["laws"].items():
        print(k, v["limit"], [(r["share"], round(r["shape"], 3)) for r in v["rows"]])
    s = out["straight"]
    for name in ("gpd", "exponential"):
        lo, hi = np.array(s[name + "_ends"])
        seen = np.array(s["seen"])
        print(
            name,
            "outside",
            int(((seen < lo) | (seen > hi)).sum()),
            "top",
            np.round(seen[-3:]),
            np.round(s[name][-3:]),
            np.round(lo[-3:]),
            np.round(hi[-3:]),
        )
