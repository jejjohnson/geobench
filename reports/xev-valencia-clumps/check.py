"""Checks of the extremal index against other ways to the same numbers. Run by hand."""

import json

import numpy as np
from clumps import CONFIG, HERE, by_gaps, read
from made import chain


fit = json.loads((HERE / "fits/fit.json").read_text())
for name in ("rain", "nights"):
    days = read(name)
    above = (days > days.quantile(CONFIG["share"])).to_numpy()
    seen = fit[name]["lines"]["one"]["seen"]
    # with r = 1 a clump begins at every day above the line whose day before is not
    begins = above & ~np.concatenate([[False], above[:-1]])
    np.testing.assert_allclose(seen["runs 1"], begins.sum() / above.sum())
    # the gaps from pandas' dates, with the formula written in moments
    when = days.index[above].to_series()
    g = when.diff().dt.days.dropna()
    moments = 2 * (g.mean() - 1) ** 2 / ((g - 1) * (g - 2)).mean()
    np.testing.assert_allclose(seen["gaps"], min(1, moments))
    print(name, {k: round(v, 2) for k, v in seen.items()})

# the simulated days have a unit Fréchet law for every θ, and the yearly maximum follows F^(nθ)
rng = np.random.default_rng(0)
for theta in (1.0, 0.6, 0.3):
    x = chain(theta, 365 * 4000, rng)
    z = -1 / np.log(0.999)
    share, below = (x <= z).mean(), (x.reshape(-1, 365).max(1) <= z).mean()
    print(
        theta,
        f"days below {share:.4f}, years below {below:.3f}, F^(nθ) {0.999 ** (365 * theta):.3f}",
    )
    assert abs(share - 0.999) < 3e-4 and abs(below - 0.999 ** (365 * theta)) < 0.03
    assert abs(by_gaps(x > z) - theta) < 0.05
print("all good")
