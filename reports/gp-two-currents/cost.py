"""Seconds for one round of the search, and for a forecast, on one core and on compiled code.

    pixi run dvc repro reports/gp-two-currents/dvc.yaml:cost
"""

import json
import time

import jax
import numpy as np
from model import HERE, Units, draw, evidence_of_waves, predict, profiles, start, value_and_slope, waves


def seconds(go, *a):
    """The median of the runs after the first one, which also compiles."""
    go = jax.jit(go)
    jax.block_until_ready(go(*a))
    out = []
    while len(out) < 3 or (sum(out) < 1 and len(out) < 50):
        t = time.perf_counter()
        jax.block_until_ready(go(*a))
        out.append(time.perf_counter() - t)
    return float(np.median(out))


if __name__ == "__main__":
    d = profiles()
    units = Units(d)
    x, y, everything, rows = units.x(d["raw"]), units.y(d["celsius"]), int(d["open"].sum()), []
    plain, free = start("plain"), start("free")
    for n in (200, 500, 1000, 2000, everything):
        i = draw(d, n, 0)
        X, Y, new = jax.numpy.asarray(x[i]), jax.numpy.asarray(y[i]), jax.numpy.asarray(x[d["hidden"]])
        row = dict(n=n)
        for name, p in (("plain", plain), ("free", free)):
            w = waves(300, 7 if name == "plain" else 2)
            row[f"{name} waves"] = seconds(jax.grad(lambda q: evidence_of_waves(q, name, X, Y, w)), p)  # noqa: B023
            if n <= 2000:
                row[name] = seconds(lambda q: value_and_slope(q, name, X, Y, 0.0, None), p)  # noqa: B023
        if n <= 2000:
            row["forecast"] = seconds(lambda q: predict(q, "free", X, Y, new), free)  # noqa: B023
        rows.append(row)
        print(row, flush=True)
    (HERE / "fits/cost.json").write_text(json.dumps(rows, indent=1) + "\n")
