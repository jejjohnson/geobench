"""The numbers of the page on averages. A minute and a half on four cores."""

import json
import time

import numpy as np
from buoys import (
    HERE,
    along_surface,
    average,
    east_north,
    fair,
    folds,
    hours,
    left_out,
    local_line,
    nearest,
    shares,
    solve,
    squares,
)

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LENGTHS = CONFIG["lengths"]
RIDGES = CONFIG["ridges"]
SHORT, LONG = CONFIG["short"], CONFIG["long"]  # for the kernel with a kink
WAYS = {
    "nearest": (nearest, [()]),
    "average": (average, [(h,) for h in LENGTHS]),
    "surface": (along_surface, [(200.0,)]),
    "fair": (fair, [(h,) for h in LENGTHS]),
    "line": (local_line, [(h,) for h in LENGTHS]),
    "solve": (solve, [(h, c) for h in LENGTHS for c in RIDGES]),
    "average, kink": (average, [(h, "kink") for h in SHORT]),
    "line, kink": (local_line, [(h, "kink") for h in SHORT]),
    "solve, kink": (solve, [(h, c, "kink") for h in LONG for c in RIDGES]),
}


if __name__ == "__main__":
    began = time.perf_counter()
    H = hours()
    said = dict(
        many=[len(h["y"]) for h in H],
        lengths=LENGTHS,
        ridges=RIDGES,
        coldest=float(min(h["y"].min() for h in H)),
        warmest=float(max(h["y"].max() for h in H)),
        ways={},
        table={},
    )
    said["mean"] = rms(np.concatenate([h["y"] - h["y"].mean() for h in H]))
    off = {}
    for name, (way, settings) in WAYS.items():
        all_off = {s: [left_out(h, way, *s) for h in H] for s in settings}
        said["table"][name] = [[*s, rms(np.concatenate(v))] for s, v in all_off.items()]
        # each hour with the setting that is best in the eleven others
        best = [
            min(
                settings,
                key=lambda s: sum(
                    (v**2).sum() for j, v in enumerate(all_off[s]) if j != k
                ),
            )
            for k in range(12)
        ]
        off[name] = [all_off[s][k] for k, s in enumerate(best)]
        v = np.concatenate(off[name])
        said["ways"][name] = dict(
            error=rms(v),
            middle=float(np.median(abs(v))),
            hours=[rms(q) for q in off[name]],
            settings=best,
        )

    # how one-sided are the neighbours? the middle of the shares, seen from the place, in lengths
    h = 300.0
    side, alone = [], []
    for hour in H:
        P, group = hour["places"], folds(len(hour["y"]))
        s, a = np.empty(len(P)), np.empty(len(P))
        for i in range(len(P)):
            old = P[group != group[i]]
            w = shares(squares(P[i : i + 1], old), h)[0]
            s[i] = np.hypot(*(w @ east_north(old, P[i]))) / h
            a[i] = np.sqrt(squares(P[i : i + 1], old).min())
        side.append(s), alone.append(a)
    side, alone = np.concatenate(side), np.concatenate(alone)
    cut = np.percentile(side, [0, 20, 40, 60, 80, 100])
    said["side"] = dict(
        cut=cut.tolist(),
        alone=[],
        errors={k: [] for k in ("average", "line", "solve", "solve, kink")},
    )
    for a, b in zip(cut, cut[1:], strict=False):
        q = (side >= a) & (side <= b)
        said["side"]["alone"].append(float(np.median(alone[q])))
        for k in said["side"]["errors"]:
            said["side"]["errors"][k].append(rms(np.concatenate(off[k])[q]))
    # the largest twentieth of the errors of the average: their part of the squares, and how lonely these buoys are
    v = np.concatenate(off["average"]) ** 2
    q = v >= np.quantile(v, 0.95)
    said["worst"] = dict(
        part=float(v[q].sum() / v.sum()),
        alone=float(np.median(alone[q])),
        all=float(np.median(alone)),
    )
    v = {k: said["ways"][k]["hours"] for k in WAYS}
    said["wins"] = {
        f"{a} beats {b}": sum(p < q for p, q in zip(v[a], v[b], strict=True))
        for a, b in (
            ("line", "average"),
            ("line", "solve"),
            ("solve, kink", "line"),
            ("solve, kink", "solve"),
            ("fair", "average"),
        )
    }
    (HERE / "fits/smooth.json").write_text(json.dumps(said) + "\n")
    for k, v in said["ways"].items():
        print(
            k,
            round(v["error"], 3),
            round(v["middle"], 3),
            v["settings"],
            np.round(v["hours"], 2),
        )
    print({k: v for k, v in said.items() if k not in ("ways", "table")})
    for k, v in said["table"].items():
        print(k, [[*q[:-1], round(q[-1], 3)] for q in v])
    print(time.perf_counter() - began)
