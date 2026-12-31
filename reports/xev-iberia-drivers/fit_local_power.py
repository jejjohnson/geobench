"""Tutorial 7.6: made records of one gauge with a known effect of the sea, and how often a fit sees it. Writes `fits/local_power.json`."""

import json

import jax
import numpy as np
from fit_local_sea import CONFIG, HOW, KEY
from laws import ENDS, HERE, posteriors
from pyrox_xtreme.primitives import gev_icdf


def made(v, sea):
    """Made records of one gauge: how often a true effect is found, by the number of years. `sea` has a row for each real year and a column for each month."""
    asked, rng = CONFIG["made"], np.random.default_rng(CONFIG["seed"])
    base, scale, shape = v[0], np.exp(v[2]), v[-1]
    out, n = [], asked["records"]
    for years in asked["years"]:
        x = sea[rng.integers(0, len(sea), (n, years))].reshape(n, -1)
        u = rng.random(x.shape)
        rows = []
        for effect in asked["effects"]:
            by = (1 + effect) ** x
            y = np.maximum(by * np.asarray(gev_icdf(u, base, scale, shape)), 0.0)
            draws, _ = posteriors(
                jax.random.split(KEY, n),
                y,
                x[:, :, None],
                np.ones_like(y),
                many=asked["draws"],
                **HOW,
            )
            low, high = np.quantile(
                100 * np.expm1(np.asarray(draws)[:, :, 1]), ENDS[1:], axis=1
            )
            rows.append(
                dict(
                    found=float((low > 0).mean()),
                    wrong=float((high < 0).mean()),
                    width=float(np.median(high - low)),
                )
            )
        out.append(rows)
    return out


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/local_sea.json").read_text())
    out = made(np.array(fit["law"]), np.array(fit["autumns"]))
    (HERE / "fits/local_power.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
