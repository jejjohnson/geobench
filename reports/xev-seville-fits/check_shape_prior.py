"""Checks of tutorial 6.2: the table of a record against chapter 4's grid, NUTS against the table, and the prior for rivers against the paper's mean and spread."""

import json

import numpy as np
from laws import level, log_density, seville
from shared import HERE

from geobench.tutorials.grids import GridPosterior, weighted_quantiles
from geobench.tutorials.settings import read_settings


fit = json.loads((HERE / "fits/shape_prior.json").read_text())
names, shapes = fit["names"], np.array(fit["shapes"])
priors = np.array(fit["priors"])

mean = priors @ shapes
spread = np.sqrt(priors @ shapes**2 - mean**2)
print("means", dict(zip(names, mean.round(3))), "spreads", spread.round(3))
assert abs(mean[names.index("rivers")] - 0.10) < 0.001  # Martins and Stedinger (2000)
assert abs(spread[names.index("rivers")] - 0.122) < 0.002

y = seville().to_numpy()
centre, sd = fit["heat"]["centre"], fit["heat"]["sd"]
prior = lambda location, scale, shape: (
    -0.5
    * (((location - 40) / 5) ** 2 + (scale / 5) ** 2 + ((shape - centre) / sd) ** 2)
)
grid = GridPosterior(
    dict(location=(39, 45, 81), scale=(0.8, 5, 81), shape=(-0.6, 0.2, 81)),
    prior,
    lambda v, location, scale, shape: log_density(v, location, scale, shape),
)
weights = grid.weights(sum(grid.each(v) for v in y[-15:]))
ends = weighted_quantiles(level(100, **grid.cells), weights, (0.5, 0.05, 0.95))
ours = fit["seville"]["15"]["level"][names.index("heat")]
print("15 years, prior for heat:", ends.round(2), "and by the table", np.round(ours, 2))
assert np.abs(ends - ours).max() < 0.1

for run in fit["chains"]:
    ours = fit["seville"][str(run["years"])]["shape"][names.index(run["prior"])]
    off = np.abs(np.array(run["shape"]) - ours).max()
    print(
        run["prior"],
        run["years"],
        run["target"],
        "off by",
        round(off, 3),
        "failed",
        round(run["failed"], 3),
    )
    assert run["target"] < 0.9 or off < 0.06
print("all good")
