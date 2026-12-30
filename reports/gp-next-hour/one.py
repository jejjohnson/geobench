"""Three days at one station: the forecast of every model for every five minutes, and the inside of two stacks.

pixi run dvc repro reports/gp-next-hour/dvc.yaml:one
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from model import HERE, analogs, cases, fit, halves, predict, scores
from scipy.spatial import cKDTree

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def density(said, grid):
    """The forecast's density on a grid, a row for each case."""
    mean, var, share = said
    return sum(
        np.exp(s)
        * np.exp(-0.5 * (grid - m[:, None]) ** 2 / v[:, None])
        / np.sqrt(2 * np.pi * v[:, None])
        for s, m, v in zip(share, mean, var, strict=True)
    )


if __name__ == "__main__":
    x, y, at, hidden, scale = halves(CONFIG["station"])
    middle, spread = scale["y"]
    raw, later, day = cases(CONFIG["station"], every=1)
    shown = np.isin(day.astype(int), CONFIG["days"])
    assert (day[shown] // 7 % 2 == 1).all()  # from the weeks that no fit has seen
    here = (raw[shown] - scale["x"][0]) / scale["x"][1]
    grid = np.linspace(*CONFIG["grid"])
    kept = dict(day=day[shown], now=raw[shown, 0], later=later[shown], grid=grid)
    # an hour with broken clouds, and what happened after the hours that were most like it
    example = int(np.argsort(raw[shown, 2])[int(CONFIG["broken"] * shown.sum())])
    kept |= dict(
        example=example,
        like=middle + spread * y[cKDTree(x).query(here[example], CONFIG["like"])[1]],
    )
    layer = eqx.filter_jit(lambda layer, at: layer(at))
    for kind in CONFIG["models"]:
        if kind == "analogs":
            say = lambda places: analogs(x, y, places, spread)
        else:
            deep, noise, between, _ = fit(kind, x, y, spread, seed=CONFIG["seed"])
            say = lambda places, deep=deep, noise=noise, between=between: predict(
                deep, noise, between, places
            )
        print(kind, round(scores(say(at), hidden, spread)["nats"], 3), flush=True)
        kept[f"{kind}_density"] = density(say(here), (grid - middle) / spread) / spread
        if (
            kind in CONFIG["opened"]
        ):  # the hidden number of each case, and the curve that turns it into clearness
            first, second = deep.layers
            number, var = (np.asarray(a[:, 0]) for a in layer(first, jnp.asarray(here)))
            up = np.sign(
                np.corrcoef(np.asarray(layer(first, jnp.asarray(x))[0][:, 0]), y)[0, 1]
            )
            h = np.linspace(*CONFIG["reach"])
            mean, wide = (
                np.asarray(a[:, 0]) for a in layer(second, jnp.asarray(up * h)[:, None])
            )
            kept |= {
                f"{kind}_number": np.stack([up * number, np.sqrt(var)]),
                f"{kind}_curve": np.stack(
                    [h, middle + spread * mean, spread * np.sqrt(wide)]
                ),
                f"{kind}_noise": spread * np.sqrt(noise),
            }
            if between is not None:
                kept[f"{kind}_points"] = np.stack(
                    [up * np.asarray(between[0][:, 0]), np.exp(np.asarray(between[1]))]
                )
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/one.npz", **{k: np.asarray(v, np.float32) for k, v in kept.items()}
    )
