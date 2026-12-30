"""Checks of tutorial 8.1 against other ways to the same numbers. Run by hand."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from fit_linear_trend import CONFIG
from laws import on_grid, three
from moving import HERE, posterior
from pyrox_xtreme.primitives import gev_log_prob
from trends import later_years, level, numbers, record, straight


fit = json.loads((HERE / "fits/linear_trend.json").read_text())
years, y = record()

# standing still: the weighted draws against chapter 4's grid
draws, w = posterior(
    jnp.asarray(y), straight(years, years.mean(), 0.0), 20000, jax.random.key(1)
)
grid = on_grid(
    dict(location=(40, 43.6, 61), scale=(1.0, 3.0, 61), shape=(-0.55, 0.3, 61))
)
cells = grid.weights(sum(grid.each(v) for v in y))
for name, mine in dict(location=draws[:, 0], shape=draws[:, 3]).items():
    a, b = three(np.asarray(mine), np.asarray(w)), three(grid.cells[name], cells)
    print(name, np.round(a, 3), "grid", np.round(b, 3))
    assert np.allclose(a, b, atol=0.02)

# the page's law against NUTS, with the origin in the middle
mine, nuts = fit["priors"]["page"]["slope"], fit["origins"]["middle"]["slope"]
print("slope", np.round(mine, 3), "NUTS", np.round(nuts, 3))
assert np.allclose(mine, nuts, atol=0.02)

# the prior on the line: the origin doesn't change what is said about a year
draws, w = posterior(
    jnp.asarray(y),
    straight(years, 1951.0, CONFIG["slope_sd"]),
    20000,
    jax.random.key(1),
)
moved = three(np.asarray(level(100, draws, 7.1)), np.asarray(w))
print("2022", np.round(moved, 2), np.round(fit["priors"]["page"]["level"]["2022"], 2))
assert np.allclose(moved, fit["priors"]["page"]["level"]["2022"], atol=0.12)

# the lines of the figure are the numbers of the text
at = fit["moves"]["years"].index(2050)
assert np.allclose(
    fit["moves"]["periods"]["100"][at], fit["priors"]["page"]["level"]["2050"]
)
# the next year: a posterior that has only the years so far, with many draws and no mask
more, tops = later_years(CONFIG["until"])
every, all_y = np.append(years, more), np.append(y, tops)
for name, sd in (("moves", CONFIG["slope_sd"]), ("stands", 0.0)):
    for i in (0, 20, 45):
        n = int(np.searchsorted(every, fit["ahead"]["years"][i]))
        law = straight(every[:n], every[:n].mean(), sd)
        draws, w = posterior(jnp.asarray(all_y[:n]), law, 20000, jax.random.key(2))
        x = (every[n] - every[:n].mean()) / 10
        direct = np.log(float(w @ jnp.exp(gev_log_prob(all_y[n], *numbers(draws, x)))))
        print(name, int(every[n]), round(direct, 3), round(fit["ahead"][name][i], 3))
        assert abs(direct - fit["ahead"][name][i]) < 0.05
assert min(fit["ahead"]["moves_worth"], *(r["worth"] for r in fit["judge"])) > 50
print("all good")
