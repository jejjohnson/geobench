"""The numbers of the page on maps of the input."""

import json
from functools import partial

import numpy as np
from maps import (
    FITTED,
    HERE,
    HIDDEN,
    MAPS,
    cruises,
    doublings,
    fading,
    kernel,
    readings,
)
from scipy.optimize import minimize

from geobench.tutorials.kernels import GaussianProcess, yearly_waves
from geobench.tutorials.runs import rms


def settings(build, start, x, y):
    """The settings with the largest evidence, rounded to two digits so that the page can print them. The noise is the last one."""
    middle = np.log(start)
    loss = lambda t: (
        -GaussianProcess(build(*np.exp(t[:-1])), x, y, np.exp(t[-1])).evidence
    )
    found = min(
        (
            minimize(
                loss,
                middle + d,
                method="L-BFGS-B",
                bounds=[(m - 3, m + 3) for m in middle],
            )
            for d in (0, 0.5, -0.5)
        ),
        key=lambda r: r.fun,
    )
    return [float(f"{v:.2g}") for v in np.exp(found.x)]


def compare():
    x, y, mine = readings(FITTED)
    between, there, known = readings(HIDDEN)
    X, Y = x[mine], y[mine]
    out = {}
    models = {
        name: (partial(kernel, name), [3, *start, 0.6])
        for name, (_, start) in MAPS.items()
    }
    models["fading"] = fading, [4, 2, 2, 0.08, 0.5, 0.9, 0.05]
    for name, (build, start) in models.items():
        size, *q, noise = settings(build, start, X, Y)
        k = build(size, *q)
        fit = GaussianProcess(k, X, Y, noise)
        guess = lambda new, fit=fit: fit(new)[0]
        middle, spread = fit(x[~mine])
        held, deep = abs(middle - y[~mine]) < 1.645 * spread, x[~mine, 1] >= 100
        # a whole cruise at once: its readings at other depths would tell too much
        left = [
            GaussianProcess(k, X[X[:, 0] != t], Y[X[:, 0] != t], noise)(
                X[X[:, 0] == t]
            )[0]
            - Y[X[:, 0] == t]
            for t in np.unique(X[:, 0])
        ]
        out[name] = dict(
            size=size,
            settings=q,
            noise=noise,
            evidence=fit.evidence,
            held=dict(top=float(held[~deep].mean()), deep=float(held[deep].mean())),
            spread=dict(
                top=float(spread[~deep].mean()), deep=float(spread[deep].mean())
            ),
            cruise=rms(np.concatenate(left)),
            depths=rms(guess(between[known]) - there[known]),
            later=rms(guess(x[~mine]) - y[~mine]),
            both=rms(guess(between[~known]) - there[~known]),
        )
        print(
            name,
            json.dumps(
                {
                    a: round(b, 2) if isinstance(b, float) else b
                    for a, b in out[name].items()
                }
            ),
            flush=True,
        )
    # two simple rivals: a straight line between the depths of the same cruise, and two waves a year for each depth
    line = {
        word: rms(
            [
                np.interp(to(z), to(X[X[:, 0] == t, 1]), Y[X[:, 0] == t]) - v
                for (t, z), v in zip(between[known], there[known], strict=True)
            ]
        )
        for word, to in (("metres", lambda z: z), ("doublings", doublings))
    }
    waves = []
    for z in FITTED:
        old, new = X[:, 1] == z, ~mine & (x[:, 1] == z)
        waves.append(
            yearly_waves(x[new, 0])
            @ np.linalg.lstsq(yearly_waves(X[old, 0]), Y[old], rcond=None)[0]
            - y[new]
        )
    return dict(
        maps=out,
        std={z: float(y[x[:, 1] == z].std()) for z in FITTED},
        line=line,
        waves=rms(np.concatenate(waves)),
        fitted=len(Y),
        between=int(known.sum()),
        later=int((~mine).sum()),
        both=int((~known).sum()),
        mean=dict(depths=rms(there[known] - Y.mean()), later=rms(y[~mine] - Y.mean())),
    )


def months():
    """The mean of all cruises for each month and depth, and the month at which each depth is warmest."""
    out = {}
    for z in (10, 20, 30, 50, 75, 100):
        year, value, _ = cruises(z)
        month = (12 * year).astype(int) % 12
        out[z] = [float(value[month == m].mean()) for m in range(12)]
    print({z: int(np.argmax(v)) + 1 for z, v in out.items()})
    return out


if __name__ == "__main__":
    said = dict(compare=compare(), months=months())
    print({k: v for k, v in said["compare"].items() if k != "maps"})
    (HERE / "fits/input.json").write_text(json.dumps(said, indent=1) + "\n")
