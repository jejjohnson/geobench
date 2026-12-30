"""The fits of the page: one hidden number and two, for 300 profiles, and one new profile that is read from the top.

pixi run dvc repro reports/gp-one-number/dvc.yaml:one
"""

import json

import numpy as np
from model import HERE, Bayes, Linear, Profiles, score, weight, widening

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def seasons(x, day):
    """The share of the variance of x that a yearly wave explains."""
    turn = 2 * np.pi * day / 365.25
    F = np.c_[np.ones_like(turn), np.cos(turn), np.sin(turn)]
    return float(1 - np.var(x - F @ np.linalg.lstsq(F, x, rcond=None)[0]) / np.var(x))


if __name__ == "__main__":
    p, said, saved = Profiles(), {}, {}
    y, deep = p.celsius["test"], ~p.seen
    said.update(
        total=p.total,
        floats=len(np.unique(p.all["float"])),
        fit_floats=len(np.unique(p.about("float"))),
    )
    for numbers in range(1, CONFIG["numbers"] + 1):
        way = Bayes(p.celsius["fit"], numbers, CONFIG["steps"])
        order = np.argsort(-weight(way))
        sign = np.where(
            [np.corrcoef(way.mu[:, k], p.about("height"))[0, 1] < 0 for k in order],
            -1,
            1,
        )
        x = way.mu[:, order] * sign
        fill = lambda part, seen: way.fill(p.celsius[part], seen, CONFIG["infer"])
        wider = widening(p.celsius["spare"], *fill("spare", p.seen), deep)
        said[numbers] = dict(
            bound=way.bound, steps=way.steps, wider=wider, weight=weight(way)[order].tolist(), noise=(np.exp(way.p["noise"] / 2) * way.scale).tolist(),
            height=[float(np.corrcoef(a, p.about("height"))[0, 1]) for a in x.T], lat=[float(np.corrcoef(a, p.about("lat"))[0, 1]) for a in x.T], season=[seasons(a, p.about("day")) for a in x.T],
            **score(y, *fill("test", p.seen), deep), width=np.sqrt(way.v[:, order]).mean(0).tolist(),
        )  # fmt: skip
        saved |= {f"mu{numbers}": x, f"v{numbers}": way.v[:, order]}
        if numbers > 1:
            continue
        grid = np.linspace(*CONFIG["grid"][:2], CONFIG["grid"][2])
        m, unknown, square = way.moments(
            grid[:, None] * sign, 1e-10 * np.ones((len(grid), 1))
        )
        curve, var = way.back(m, unknown + square - m**2)
        line = Linear(p.celsius["fit"], 1)
        w, V = np.linalg.eigh(line.y.T @ line.y / len(line.y))
        axis = V[:, -1] * np.sign(V[:, -1].sum())
        straight = np.quantile(line.y @ axis, [0, 1])
        saved |= dict(
            grid=grid,
            curve=curve,
            curve_sd=np.sqrt(var),
            line=line.middle + line.scale * np.linspace(*straight, 60)[:, None] * axis,
        )
        # one test profile, known down to every level in turn
        mean, var = fill("test", p.seen)
        off = np.sqrt(((mean - y)[:, deep] ** 2).mean(1))
        i = np.argsort(off)[len(off) // 2 + CONFIG["float"]]
        steps = []
        for k in range(1, len(p.levels)):
            seen = np.arange(len(p.levels)) < k
            q = way.place(y[i : i + 1], seen, CONFIG["infer"])
            m, unknown, square = way.moments(*q)
            mean, var = way.back(m, unknown + square - m**2 + np.exp(way.p["noise"]))
            steps.append(
                dict(
                    x=float(q[0][0, 0] * sign[0]),
                    sd=float(np.sqrt(q[1][0, 0])),
                    mean=mean[0].tolist(),
                    sd_y=np.sqrt(var[0]).tolist(),
                )
            )
        said["profile"] = dict(
            steps=steps,
            celsius=y[i].tolist(),
            error=float(off[i]),
            **{
                k: float(p.about(k, "test")[i]) for k in ("lat", "lon", "day", "height")
            },
        )
    np.savez_compressed(
        HERE / "fits/one.npz",
        lat=p.about("lat"),
        lon=p.about("lon"),
        day=p.about("day"),
        height=p.about("height"),
        celsius=p.celsius["fit"],
        levels=p.levels,
        **saved,
    )
    (HERE / "fits/one.json").write_text(json.dumps(said, indent=1))
    for k in (1, 2):
        print({a: np.round(b, 3).tolist() for a, b in said[k].items()})
    print(
        said["profile"]["error"],
        [(round(s["x"], 2), round(s["sd"], 2)) for s in said["profile"]["steps"]],
    )
