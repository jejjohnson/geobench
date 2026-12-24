"""The Spanish stations and the one kernel shared by every example on the page."""

import csv, jax, jax.numpy as jnp, jax.random as jr, numpy as np, optax
import numpyro, numpyro.distributions as dist, pyrox_gp as px
from numpyro import handlers
from numpyro.infer import SVI, Trace_ELBO, MCMC, NUTS
from numpyro.infer.autoguide import AutoDelta, AutoNormal, AutoMultivariateNormal
from pyrox._core import call_contexts

jax.config.update("jax_enable_x64", True)
rows = list(csv.DictReader(open(__file__.rsplit("/", 1)[0] + "/targets.csv")))
col = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])
E, N, H = col("east_km"), col("north_km"), col("height_m")
CENTRE = np.array([E.mean(), N.mean(), H.mean()])


def scale(e, n, h):
    return jnp.asarray(
        np.stack(
            [(e - CENTRE[0]) / 100, (n - CENTRE[1]) / 100, (h - CENTRE[2]) / 1000], 1
        )
    )  # 100 km, 100 km, 1 km


X = scale(E, N, H)


def kernel(tag, ard=False, bayes=True):
    plane = px.Linear(pyrox_name=tag + "plane")
    land = px.Matern(pyrox_name=tag + "map", nu=2.5, input_dim=3 if ard else None)
    if bayes:
        for k, ps in (
            (plane, ("variance", "bias")),
            (land, ("variance", "lengthscale")),
        ):
            for p in ps:
                k.set_prior(
                    p,
                    dist.LogNormal(jnp.zeros(3), 1.0).to_event(1)
                    if ard and p == "lengthscale"
                    else dist.LogNormal(0.0, 1.0),
                )
    return plane + land, [plane, land]


# ---- hiding stations: a hidden station keeps its row, so every fold has the same shape and compiles once
def folds(scheme):
    """(repeat, 149) labels 0..4: which of 5 folds hides each station, for 4 repeats."""
    out = []
    for r, (dx, dy) in enumerate(((0, 0), (100, 0), (0, 100), (100, 100))):
        g = np.random.default_rng(r)
        if scheme == "random":
            out.append(g.permutation(len(E)) % 5)
        else:
            sq = np.unique(
                np.stack([(E + dx) // 200, (N + dy) // 200], 1),
                axis=0,
                return_inverse=True,
            )[1].ravel()
            out.append((g.permutation(sq.max() + 1) % 5)[sq])
    return np.array(out)


D2 = np.asarray(((X[:, None] - X[None]) ** 2).sum(-1))
DKM = np.hypot(E[:, None] - E[None], N[:, None] - N[None])


def neighbours(y, seen, line=True):
    """12 nearest seen stations, weights 1/d^2, after a straight line in height."""
    h = np.asarray(X[:, 2])
    c = np.polyfit(h[seen], y[seen], 1) if line else np.zeros(2)
    r = y - np.polyval(c, h)
    d = np.where(seen[None], DKM, np.inf)
    i = np.argsort(d, 1)[:, :12]
    w = 1 / np.maximum(np.take_along_axis(d, i, 1), 1) ** 2
    return (w * r[i]).sum(1) / w.sum(1) + np.polyval(c, h)
