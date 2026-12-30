"""Tutorial 6.2: priors on the shape of a GEV. What each believes on its own, what is left of it after 10 to 72 years of Seville, which one does best on made-up records and on hidden years of Iberia, and what NUTS makes of them. Writes `fits/shape_prior.json`."""

import json
import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from laws import CONFIG as SHARED, ENDS, HERE as LAWS, seville
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_icdf, gev_log_prob, gev_return_level
from shared import HERE, climb_all, gumbel_start

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PERIOD = float(SHARED["period"])
LINES = {k: jnp.linspace(a, b, int(n)) for k, (a, b, n) in CONFIG["grid"].items()}
SHAPES = np.asarray(LINES["shape"])
EDGES = jnp.geomspace(*CONFIG["levels"][:2], int(CONFIG["levels"][2]))
MIDDLES = np.asarray(jnp.sqrt(EDGES[1:] * EDGES[:-1]))


def prior_of(asked):
    """The law of the shape that a prior of the settings names."""
    if "sd" in asked:
        return dist.Normal(asked["centre"], asked["sd"])
    if asked["high"] > 1:
        beta = dist.Beta(asked["high"], asked["low"])
        return dist.TransformedDistribution(
            beta, dist.transforms.AffineTransform(-0.5, 1.0)
        )
    return dist.Uniform(asked["low"], asked["high"])


def on_shapes(law, shapes=SHAPES):
    """A prior on a grid of shapes, summing to one."""
    dense = np.nan_to_num(np.exp(np.asarray(law.log_prob(shapes))))
    dense[~np.asarray(law.support(shapes))] = 0.0
    return dense / dense.sum()


@partial(jax.jit, static_argnames="hidden")
def table(y, centre, later=None, hidden=False):
    """What a record says before any prior on the shape: for each shape, how likely the record is with every location and scale, where the 100-year level is, and how likely each later year. All that a prior on the shape does is to weigh the rows."""
    prior = SHARED["prior"]
    m0, log_s0, _ = gumbel_start(y)
    s0 = jnp.exp(log_s0)
    a, b, xi = jnp.meshgrid(*LINES.values(), indexing="ij")
    m, s = m0 + a * s0, s0 * jnp.exp(b)
    add = lambda total, v: (total + gev_log_prob(v, m, s, xi), None)
    total = jax.lax.scan(add, jnp.zeros_like(a), y)[0]
    total += (
        -0.5 * (((m - centre) / prior["reach"]) ** 2 + (s / prior["spread"]) ** 2) + b
    )
    weight = jnp.exp(total - total.max())
    n = xi.shape[-1]
    if hidden:
        one = lambda v: (weight * jnp.exp(gev_log_prob(v, m, s, xi))).sum((0, 1))
        return weight.sum((0, 1)), jax.lax.map(one, later)
    level = (gev_return_level(PERIOD, m, s, xi) - m0) / s0
    bin_ = jnp.clip(jnp.searchsorted(EDGES, level) - 1, 0, len(EDGES) - 2)
    row = jnp.broadcast_to(jnp.arange(n), xi.shape)
    counts = jnp.zeros((n, len(EDGES) - 1)).at[row, bin_].add(weight)
    return weight.sum((0, 1)), counts, m0, s0


def quantiles(at, weights):
    """The median and the ends of the range, for rows of weights."""
    share = np.cumsum(weights, -1)
    share = (share - 0.5 * weights) / share[..., -1:]
    return np.stack(
        [np.interp(ENDS, row, at) for row in share.reshape(-1, share.shape[-1])]
    ).reshape(*share.shape[:-1], 3)


def answer(y, priors, centre):
    """Shape and 100-year level under each prior: (records, priors, 3) twice."""
    each = lambda v: table(v, centre)
    said, counts, m0, s0 = (
        np.asarray(q) for q in jax.lax.map(each, y, batch_size=CONFIG["batch"])
    )
    shape = quantiles(SHAPES, said[:, None] * priors)
    level = quantiles(MIDDLES, np.einsum("pk,rkb->rpb", priors, counts))
    return shape, m0[:, None, None] + s0[:, None, None] * level, said


def far_away():
    """The hottest day of each year in the cells far from Seville: (year, cell)."""
    kept = np.load(LAWS.parent / "xev-iberia-space-maxima/fits/maxima.npz")
    lat, lon = np.radians(CONFIG["airport"])
    a, b = np.radians(kept["latitude"]), np.radians(kept["longitude"])
    turn = np.sin(a) * np.sin(lat) + np.cos(a) * np.cos(lat) * np.cos(b - lon)
    return kept["maxima"][:, 6371 * np.arccos(turn) > CONFIG["away"]]


def shapes_of(maxima):
    """The most likely shape of each cell and its squared standard error, nan where the record has no top."""
    v, spread, top = (np.asarray(q) for q in climb_all(jnp.asarray(maxima.T)))
    return np.where(top, v[:, 2], np.nan), np.where(top, spread[:, 2, 2], np.nan)


def learned(maxima):
    """A prior from the shapes of other places: their mean, and their whole scatter as if all of it were real. That's wide on purpose."""
    shapes, noise = shapes_of(maxima)
    told = dict(
        years=len(maxima),
        cells=int(np.isfinite(shapes).sum()),
        noise=float(np.sqrt(np.nanmean(noise))),
        shapes=shapes[np.isfinite(shapes)].tolist(),
    )
    return dict(centre=float(np.nanmean(shapes)), sd=float(np.nanstd(shapes))), told


def shared_summers(maxima, rng):
    """What the scatter is made of. Draw whole years with replacement, for all cells at once, and fit again: errors that all cells share move the mean, the others the scatter around it. What is left are real differences."""
    n, shapes = len(maxima), shapes_of(maxima)[0]
    again = [
        shapes_of(maxima[rng.integers(n, size=n)])[0] - shapes
        for _ in range(CONFIG["resamples"])
    ]
    own = np.nanmean(np.nanvar(again, 1))
    shared = np.nanvar(np.nanmean(again, 1))
    real = max(np.nanvar(shapes) - own, 0.0)
    return {
        k: float(np.sqrt(v)) for k, v in dict(own=own, shared=shared, real=real).items()
    }


def alone(laws):
    """What a prior says on its own about rare heat, for a place whose ordinary years are known."""
    m, s = CONFIG["typical"]
    shapes = np.linspace(*CONFIG["fine"][:2], int(CONFIG["fine"][2]))
    at = lambda t, xi: np.asarray(gev_return_level(float(t), m, s, jnp.asarray(xi)))
    out = {}
    for name, law in laws.items():
        w = on_shapes(law, shapes)
        ends = quantiles(shapes, w[None])[0]  # a level rises with the shape
        far = {str(z): float(w[at(PERIOD, shapes) > z].sum()) for z in CONFIG["hot"]}
        out[name] = dict(
            levels=[at(t, ends).tolist() for t in CONFIG["periods"]], above=far
        )
    return out


def judge(priors, rng):
    """Made-up records with a known law: how far off each prior's answer is, and where its range misses."""
    asked, (m, s), out = CONFIG["judge"], CONFIG["typical"], {}
    for name, xi in asked["shapes"].items():
        true, rows = float(gev_return_level(PERIOD, m, s, xi)), {}
        for n in asked["lengths"]:
            y = gev_icdf(jnp.asarray(rng.uniform(size=(asked["records"], n))), m, s, xi)
            shape, level, _ = answer(y, priors, SHARED["prior"]["centre"])
            rows[n] = [
                dict(
                    off=float(np.sqrt(np.mean((level[:, p, 0] - true) ** 2))),
                    typical=float(np.median(abs(level[:, p, 0] - true))),
                    middle=float(np.median(level[:, p, 0])),
                    low=float((level[:, p, 2] < true).mean()),
                    high=float((level[:, p, 1] > true).mean()),
                    ends=np.median(level[:, p, 1:], 0).tolist(),
                    shape=np.median(shape[:, p], 0).tolist(),
                    width=float(np.median(level[:, p, 2] - level[:, p, 1])),
                    shape_off=float(np.sqrt(np.mean((shape[:, p, 0] - xi) ** 2))),
                )
                for p in range(len(priors))
            ]
        out[name] = dict(level=true, shape=xi, rows=rows)
    return out


def iberia(maxima, laws, rng):
    """A few years of each cell to fit, the rest to score: the mean log density of a hidden year, for each prior. The one for heat is learned again, from the years to fit."""
    n, out = CONFIG["iberia"]["years"], []
    priors_again = []
    for _ in range(CONFIG["iberia"]["splits"]):
        order = rng.permutation(len(maxima))
        seen, hidden = maxima[order[:n]].T, maxima[order[n:]].T
        again = learned(seen.T)[0]
        priors_again.append(again)
        priors = np.array(
            [on_shapes(v) for v in {**laws, "heat": prior_of(again)}.values()]
        )
        each = lambda v: table(v[0], v[0].mean(), v[1], True)
        said, dense = (
            np.asarray(q)
            for q in jax.lax.map(
                each,
                (jnp.asarray(seen), jnp.asarray(hidden)),
                batch_size=CONFIG["batch"],
            )
        )
        whole = said @ priors.T
        out.append(
            np.log(np.einsum("pk,ryk->rpy", priors, dense) / whole[..., None]).mean(-1)
        )
    score = np.mean(out, 0)
    return dict(
        score=score.mean(0).tolist(), splits=np.mean(out, 1).tolist(), heat=priors_again
    )


def model(y, law):
    prior = SHARED["prior"]
    location = numpyro.sample("location", dist.Normal(prior["centre"], prior["reach"]))
    scale = numpyro.sample("scale", dist.HalfNormal(prior["spread"]))
    shape = numpyro.sample("shape", law)
    numpyro.sample(
        "y", GeneralizedExtremeValueDistribution(location, scale, shape), obs=y
    )


def chains(y, laws):
    """NUTS from a start at the data: steps that failed, R-hat, and the shape it ends with."""
    asked, out = CONFIG["chains"], []
    for name in asked["priors"]:
        for n in asked["years"]:
            for target in asked["target"]:
                v = gumbel_start(y[-n:])
                start = init_to_value(
                    values=dict(location=v[0], scale=jnp.exp(v[1]), shape=0.01)
                )
                run = MCMC(
                    NUTS(model, target_accept_prob=target, init_strategy=start),
                    num_warmup=asked["warmup"],
                    num_samples=asked["draws"],
                    num_chains=asked["chains"],
                    chain_method="vectorized",
                    progress_bar=False,
                )
                run.run(jax.random.PRNGKey(CONFIG["seed"]), y[-n:], laws[name])
                draws = run.get_samples(group_by_chain=True)
                said = summary(draws)["shape"]
                out.append(
                    dict(
                        prior=name,
                        years=n,
                        target=target,
                        failed=float(run.get_extra_fields()["diverging"].mean()),
                        rhat=float(said["r_hat"]),
                        worth=float(said["n_eff"]),
                        shape=np.quantile(draws["shape"], ENDS).tolist(),
                        level=np.quantile(
                            gev_return_level(
                                PERIOD,
                                *(draws[k] for k in ("location", "scale", "shape")),
                            ),
                            ENDS,
                        ).tolist(),
                        means=np.asarray(draws["shape"].mean(1)).tolist(),
                    )
                )
    return out


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="There are not enough devices")
    rng, record = np.random.default_rng(CONFIG["seed"]), seville()
    y = jnp.asarray(record.to_numpy())
    maxima = far_away()
    heat, away = learned(maxima)
    away["parts"] = shared_summers(maxima, np.random.default_rng(CONFIG["seed"]))
    print("heat", heat, {k: v for k, v in away.items() if k != "shapes"})
    asked = {**CONFIG["priors"], "heat": heat}
    laws = {k: prior_of(v) for k, v in asked.items()}
    grids = {k: on_shapes(v) for k, v in laws.items()}
    priors = np.array(list(grids.values()))
    out = dict(
        first=int(record.index[0].year),
        maxima=y.tolist(),
        heat=heat,
        away=away,
        names=list(laws),
        shapes=SHAPES.tolist(),
        priors=priors.tolist(),
    )
    out["alone"] = alone(laws)
    for k, v in out["alone"].items():
        print(
            k,
            np.round(v["levels"][CONFIG["periods"].index(int(PERIOD))], 1),
            np.round(list(v["above"].values()), 3),
        )
    out["seville"] = {}
    for n in CONFIG["years"]:
        shape, level, said = answer(y[None, -n:], priors, SHARED["prior"]["centre"])
        proof = said[0] @ priors.T
        out["seville"][n] = dict(
            said=(said[0] / said[0].max()).tolist(),
            shape=shape[0].tolist(),
            level=level[0].tolist(),
            proof=(proof / proof.max()).tolist(),
        )
        print(
            n,
            *[
                f"{k}: {a.round(2)} {b.round(1)}"
                for k, a, b in zip(laws, shape[0], level[0])
            ],
            sep="\n   ",
        )
    out["judge"] = judge(priors, rng)
    for k, v in out["judge"].items():
        for n, rows in v["rows"].items():
            print(
                k,
                n,
                round(v["level"], 1),
                *[
                    f"{a}: off {r['off']:.2f} typ {r['typical']:.2f} mid {r['middle']:.1f} low {r['low']:.2f} high {r['high']:.2f} width {r['width']:.1f}"
                    for a, r in zip(laws, rows)
                ],
                sep="\n   ",
            )
    out["iberia"] = iberia(maxima, laws, rng)
    print(
        "iberia",
        dict(zip(laws, np.round(out["iberia"]["score"], 4).tolist())),
        np.round(out["iberia"]["splits"], 3).tolist(),
        out["iberia"]["heat"],
    )
    out["chains"] = chains(y, laws)
    for r in out["chains"]:
        print(
            {
                k: np.round(v, 3).tolist() if not isinstance(v, str) else v
                for k, v in r.items()
                if k != "means"
            },
            "means",
            np.round([min(r["means"]), max(r["means"])], 2),
        )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/shape_prior.json").write_text(json.dumps(out))
