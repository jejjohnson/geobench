"""The figures of the page on inducing states, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-island-hum/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/inducing_states.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/inducing_states.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import json

import jax.numpy as jnp
import numpy as np
import pandas as pd
from model import HERE, MINUTES, calm, one_core, read_hum, read_waves
from pyrox_ssm import InducingStatesPrior, MaternSDE
from short import NAMES, matern

from geobench.tutorials.figures import figure_module, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = {
    KUROSHIO / "many.js": ("range", "spaced", "choose"),
}
DAY = CONFIG["day"]  # of January: a storm arrives
SPACINGS = CONFIG["spacings"]  # of the memory
FIGURES = {
    "data": "A year of hum and a buoy with holes",
    "past": "One height, many futures",
    "lost": "What is lost between two inducing times",
    "matrices": "Who talks to whom",
    "nats": "The spacing decides",
    "settings": "What the bound says about the settings",
    "cost": "Seconds for a longer record",
    "silent": "The waves while the buoy was silent",
}


def numbers(values, digits=2):
    return [None if not np.isfinite(v) else round(float(v), digits) for v in values]


def lost(order, spacing, points=41):
    """Share of the variance that is still open between two inducing times: states, and values on a long row."""
    theta, inside = np.zeros(4), np.linspace(0, spacing, points)
    prior = InducingStatesPrior(
        MaternSDE(jnp.ones(()), jnp.ones(()), order=order), jnp.array([0.0, spacing])
    )
    row = spacing * np.arange(-12, 14)
    K = matern(row[:, None] - row, theta, order) + 1e-10 * np.eye(len(row))
    k = matern(row[:, None] - inside, theta, order)
    return numbers(prior.project(jnp.asarray(inside)).lost, 4), numbers(
        1 - np.sum(k * np.linalg.solve(K, k), 0), 4
    )


def links(times=8, spacing=0.5, noise=0.5, readings=40):
    """Partial correlations of q(u) for a few inducing times: values, and states."""
    theta, Z = np.zeros(4), spacing * np.arange(times)
    t = np.linspace(0, Z[-1], (times - 1) * readings)
    K, k = matern(Z[:, None] - Z, theta, 1), matern(Z[:, None] - t, theta, 1)
    W = np.linalg.solve(K, k)
    values = np.linalg.inv(K) + W @ W.T / noise**2
    prior = InducingStatesPrior(
        MaternSDE(jnp.ones(()), jnp.ones(()), order=1), jnp.asarray(Z)
    )
    index, weights, _ = map(np.asarray, prior.project(jnp.asarray(t)))
    states = np.array(prior._precision()[0].as_matrix())
    for m, w in zip(index, weights, strict=True):
        states[2 * m : 2 * m + 4, 2 * m : 2 * m + 4] += np.outer(w, w) / noise**2

    def share(P):
        size = np.sqrt(np.diag(P))
        return [numbers(row, 6) for row in np.abs(P / np.outer(size, size))]

    return dict(values=share(values), states=share(states))


def figure_data():
    times, y, seen = read_hum()
    waves = read_waves()
    year, silent = (
        np.load(HERE / "fits/year.npz"),
        pd.read_csv(HERE / "fits/silent.csv", index_col=0, parse_dates=True),
    )
    fit = json.loads((HERE / "fits/year.json").read_text(encoding="utf-8"))
    exact = json.loads((HERE / "fits/exact.json").read_text(encoding="utf-8"))
    spacing, refit, cost, tested = (
        pd.read_csv(HERE / f"fits/{name}.csv")
        for name in ("spacing", "refit", "cost", "waves")
    )
    start = (DAY - 1) * MINUTES
    day = slice(start, start + MINUTES)
    curves = {}
    for (kernel, kind), rows in spacing.groupby(["kernel", "kind"], sort=False):
        curves.setdefault(kernel, {})[kind] = [
            [
                int(r.a_day),
                float(f"{max(r.nats, 1e-3):.3g}"),
                float(f"{r.mean_error:.3g}"),
            ]
            for r in rows.itertuples()
        ]
    return dict(
        year=numbers(year["mean"][::3], 2),
        height=numbers(waves["46025"][::3], 1),
        day=numbers(np.where(seen, y, np.nan)[day], 2),
        day_map=numbers(year["mean"][start // 60 : start // 60 + 24], 3),
        day_bar=numbers(year["sd"][start // 60 : start // 60 + 24], 3),
        lost={name: [dict(zip(("states", "values"), lost(order, s), strict=True)) for s in SPACINGS] for order, name in enumerate(NAMES)},
        links=links(),
        nats=curves,
        score={name: round(one["score"], 1) for name, one in exact.items()},
        refit=dict(a_day=refit["a_day"].tolist(), memory=numbers(refit["memory_days"], 3), noise=numbers(refit["noise"], 4), size=numbers(refit["size"], 3)),
        exact={name: round(exact[NAMES[1]][key], 4) for name, key in (("memory", "memory_days"), ("noise", "noise"), ("size", "size"))},
        cost={way: [[int(r.days), float(f"{r.seconds:.3g}")] for r in rows.itertuples()] for way, rows in cost.groupby("way", sort=False)},
        silent=dict(
            first=str(silent.index[0]),
            buoy=numbers(silent["46025"], 2), hum=numbers(silent["hum"], 2), near=numbers(silent["near"], 2), line=numbers(silent["line"], 2),
            spread=round(float(silent["spread"].iloc[0]), 4),
        ),
        tested={r.way: round(r.log_error, 3) for r in tested.itertuples()},
        memory=round(fit["memory_days"], 3),
        dropped=int((seen & ~calm(y, seen)).sum()),
    )  # fmt: skip


if __name__ == "__main__":
    one_core()
    module = with_data(
        figure_module(
            INTRO / "start.js", "gp_inducing_states.md", [HERE / "hum.js"], BORROWED
        ),
        figure_data(),
        ascii_only=False,
    )
    print(
        write_figures(
            HERE / "html", "inducing_states", module, FIGURES, INTRO / "start.css"
        )
    )
