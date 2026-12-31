"""The second half of tutorial 13.5: the summers after a cut, told by the ones before it."""

import json

import jax
import numpy as np
from fields import CONFIG as FIELDS, HERE, matern
from fit_location import told
from pyrox_xtreme.primitives import gev_icdf, gev_log_prob, gev_log_survival
from trend import FIRST, features, places, run, stations, warming

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
MODELS = {
    "still": dict(slopes="still", push=True),
    "one": dict(slopes="one", push=True),
    "map": dict(slopes="map", push=True),
    "apart": dict(slopes="map", push=False),
}


def ahead(d, X, z, rng):
    """Location, scale and shape of new summers, for each draw: (draw, station, year). A push is drawn from what the draw knows about pushes."""
    where = d["level"][..., None] + d["slopes"][..., None] * z
    if "push_size" in d:
        for i, (size, length) in enumerate(zip(d["push_size"], d["push_length"], strict=True)):
            root = np.linalg.cholesky(np.asarray(matern(1.0, length, X, X)) + FIELDS["jitter"] * np.eye(len(X)))
            where[i] += size * root @ rng.normal(size=where[i].shape)
    return where, np.exp(d["scales"])[..., None], d["shape"][:, None, None]


if __name__ == "__main__":
    where, y = stations()
    cut = CONFIG["cut"] - FIRST
    warm = warming()
    middle = warm[:cut].mean()
    X, F, z = places(where), features(where), warm - middle
    new = y[:, cut:]
    seen = np.isfinite(new)
    # the mean of a summer over the stations that have it
    mean = lambda v: np.where(seen, v, 0.0).sum(-2) / seen.sum(0)
    out = dict(cut=CONFIG["cut"], stations=int(seen.sum(0).min()), truth=mean(new).tolist(), models={})
    for name, which in MODELS.items():
        d, how = run(X, F, z[:cut], y[:, :cut], seed=CONFIG["seed"], **which)
        rng = np.random.default_rng(CONFIG["seed"])
        law = ahead(d, X, z[cut:], rng)
        nats = np.asarray(jax.nn.logsumexp(gev_log_prob(np.where(seen, new, 30.0), *law), 0)) - np.log(len(law[0]))
        chance = np.exp(np.asarray(gev_log_survival(np.where(seen, new, 30.0), *law))).mean(0)
        # whole summers from the same draws
        made = np.asarray(gev_icdf(rng.uniform(size=law[0].shape), *law))
        whole = told(mean(made))
        truth = np.asarray(out["truth"])
        out["models"][name] = how | dict(
            nats=float(nats[seen].mean()),
            passed={str(r): float(100 * (chance[seen] < r).mean()) for r in CONFIG["rare"]},
            pace=told(d["slopes"].mean(1)).tolist(),
            summers=whole.tolist(),
            inside=int(((truth > whole[:, 1]) & (truth < whole[:, 2])).sum()),
            off=float((truth - whole[:, 0]).mean()),
        )
        print(name, json.dumps({k: v for k, v in out["models"][name].items() if k != "summers"}), flush=True)
    (HERE / "fits/trend_tests.json").write_text(json.dumps(out))
