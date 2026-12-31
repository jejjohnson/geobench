"""The numbers of tutorial 13.5: how fast the hottest day of the summer warms at each place of mainland Spain and the Balearic Islands, with and without summers that are hot in whole regions."""

import json

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pandas as pd
from fields import HERE, ball
from fit_location import told
from pyrox_gp import GPPrior
from trend import FIRST, LAST, features, places, run, stations, warming

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def on_map(draws, name, X, C, off, start, key):
    """A field at the cells C, one map for each draw: what the stations' values say about it, without the bits of their own. `off` is what the mean of the field leaves over at the stations, `start` its mean at the cells: (draw, place)."""

    @jax.jit
    def one(asked):
        size, own, length, off, start, key = asked
        kernel = kl.Matern(nu=1.5, lengthscale=length, variance=size**2 + CONFIG["least"] ** 2)
        after = GPPrior(kernel, X).condition(off, own**2 + CONFIG["least"] ** 2)
        return start + after.sample(key, C, joint=True)[0]

    dials = (jnp.asarray(draws[f"{name}_{k}"]) for k in ("size", "own", "length"))
    keys = jax.random.split(key, len(off))
    return np.asarray(jax.lax.map(one, (*dials, jnp.asarray(off), jnp.asarray(start), keys)))


def alone(y, z):
    """A straight line through each record: its slope and the slope's error, as if the station were by itself."""
    out = []
    for r in y:
        seen = np.isfinite(r)
        (slope, _), cov = np.polyfit(z[seen], r[seen], 1, cov=True)
        out.append((slope, np.sqrt(cov[0, 0])))
    return np.array(out)


if __name__ == "__main__":
    where, y = stations()
    warm = warming()
    middle = warm.mean()
    X, F, z = places(where), features(where), warm - middle
    cells = pd.read_csv(HERE / "data/iberia_cells.csv").rename(columns=dict(height="altitude"))
    C, G = places(cells), features(cells)
    out, maps = dict(models={}), {}
    for name, push in dict(apart=False, together=True).items():
        d, how = run(X, F, z, y, push=push, seed=CONFIG["seed"])
        names = [k for k, v in d.items() if v.ndim == 1]
        out["models"][name] = how | dict(
            dials={k: told(d[k]).tolist() for k in names},
            beta=told(d["beta"]).tolist(),
            slopes=told(d["slopes"]).tolist(),
            # the mean over the stations, and how much one of them differs from it
            all=told(d["slopes"].mean(1)).tolist(),
            spread=told(d["slopes"].std(1)).tolist(),
            # how often a station warms faster than the mean over the land
            faster=(d["slopes"] > 1).mean(0).tolist(),
        )
        print(name, json.dumps({k: v for k, v in out["models"][name].items() if k not in ("slopes", "faster")}), flush=True)
    some = np.linspace(0, len(d["pace"]) - 1, CONFIG["maps"]).astype(int)
    d = {k: v[some] for k, v in d.items()}
    one, two = jax.random.split(jax.random.PRNGKey(CONFIG["seed"]))
    slope = on_map(d, "slope", X, C, d["slopes"] - d["pace"][:, None], np.repeat(d["pace"][:, None], len(C), 1), one)
    base = d["centre"][:, None] + d["beta"] @ F.T
    level = on_map(d, "level", X, C, d["level"] - base, d["centre"][:, None] + d["beta"] @ G.T, two)
    maps = dict(slope=told(slope), level=told(level), today=told(level + slope * z[-1]))
    # the push of each summer on the map: the mean over the draws
    raw = d["pushes"]  # (draw, station, year)

    @jax.jit
    def spread_out(asked):
        length, push = asked
        k = kl.Matern(nu=1.5, lengthscale=length, variance=1.0)
        return k(C, X) @ jnp.linalg.solve(k(X, X) + CONFIG["jitter"] * jnp.eye(len(X)), push)

    maps["pushes"] = np.mean([spread_out(q) for q in zip(d["push_length"], raw, strict=True)], 0)
    out |= dict(
        years=[FIRST, LAST],
        warming=warm.tolist(),
        middle=float(middle),
        alone=alone(y, z).tolist(),
        level=told(d["level"]).tolist(),
        # the mean push over the stations, by summer
        summers=told(raw.mean(1)).tolist(),
        land=dict(slope=told(slope.mean(1)).tolist(), low=float(slope.mean(0).min()), high=float(slope.mean(0).max())),
    )
    (HERE / "fits/trend.json").write_text(json.dumps(out))
    np.savez_compressed(HERE / "fits/trend.npz", **{k: np.asarray(v).astype("f4") for k, v in maps.items()})
    print(json.dumps(out["land"]), np.quantile(maps["today"][:, 0], [0, 0.5, 1]))
