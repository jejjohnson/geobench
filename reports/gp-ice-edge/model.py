"""The readings, the stacked GPs of the page, and the two rivals with one layer."""

import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import optax
import pyrox_gp as px
from jax.scipy.special import logsumexp, ndtr
from scipy.cluster.vq import kmeans2
from scipy.optimize import minimize

from geobench.tutorials.globe import equal_area_map
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
EARTH = 6.371  # 1000 km, the unit of the map


def cells(day):
    """Of every cell of sea on the map: place, share of ice (0 to 1), and area up to a factor."""
    with np.load(HERE / "data/ice.npz") as file:
        x, ice = (
            equal_area_map(
                file["lat"].astype(float),
                file["lon"].astype(float),
                CONFIG["middle"],
                EARTH,
            ),
            file["ice"][list(file["days"]).index(day)] / 100,
        )
        area = np.cos(np.radians(file["lat"].astype(float)))
    inside = (abs(x) < CONFIG["half"]).all(1)
    return x[inside], ice[inside], area[inside]


def readings(day, many):
    """`many` cells to read and `test` others, drawn at random over the area. More readings hold the fewer ones."""
    x, ice, area = cells(day)
    drawn = np.random.default_rng([CONFIG["seed"], day]).choice(
        len(x), CONFIG["test"] + 1000, replace=False, p=area / area.sum()
    )
    read, hidden = drawn[CONFIG["test"] :][:many], drawn[: CONFIG["test"]]
    return x[read], ice[read], x[hidden], ice[hidden]


class Squashed(eqx.Module):
    """A reading is an S-curve of f plus noise: 0 for f far below 0, 1 far above. `mean` and `spread` undo the scaling."""

    noise: jax.Array
    mean: float
    spread: float

    def share(self, f):
        return (jax.nn.sigmoid(f) - self.mean) / self.spread

    def log_prob(self, f, y):
        return -0.5 * (
            (y - self.share(f)) ** 2 / self.noise + jnp.log(2 * jnp.pi * self.noise)
        )


def pieces(x, y, kinds, weights, width):
    """Fixed parts and free numbers of a stack. `kinds`: a letter for each layer, p for points and w for waves."""
    key, depth = jax.random.key(CONFIG["seed"]), len(kinds)
    points = jnp.asarray(
        kmeans2(np.asarray(x), min(weights, len(x)), minit="++", seed=CONFIG["seed"])[0]
    )
    if (
        width == 1
    ):  # the first hidden number starts along the direction in which the readings rise
        slope = np.linalg.lstsq(np.c_[x, np.ones(len(x))], np.asarray(y), rcond=None)[
            0
        ][:2, None]
        first, inner = (
            jnp.asarray(slope / np.linalg.norm(slope)),
            jnp.linspace(*CONFIG["inner_reach"], CONFIG["inner_points"])[:, None],
        )
    else:  # two hidden numbers start as the place itself
        first, inner = jnp.eye(2), points
    free, waves = [], []
    for i, kind in enumerate(kinds):
        last, D = i == depth - 1, 2 if i == 0 else width
        at = points if i == 0 else inner
        count, Q = len(at) if kind == "p" else 2 * (weights // 2), 1 if last else width
        one = dict(
            length=jnp.full(D, jnp.log(CONFIG["length"])),
            variance=jnp.log(1.0 if last else CONFIG["inner_variance"]),
        )
        one |= dict(
            mean=jnp.zeros((Q, count)),
            scale=jnp.tile(
                (1.0 if last else CONFIG["inner_scale"]) * jnp.eye(count), (Q, 1, 1)
            ),
        )
        if kind == "p":
            one["points"] = at
        if not last:
            one["linear"] = first if i == 0 else jnp.eye(width)
        free.append(one)
        unit = kl.Matern(1.0, 1.0, nu=CONFIG["nu"])
        waves.append(
            px.RandomFeatureLayer.init(
                jax.random.fold_in(key, i), unit, D, 1, num_features=weights // 2
            ).frequencies
            if kind == "w"
            else None
        )
    return free, waves


def stack(free, waves):
    """The deep GP of pyrox-gp with these numbers."""
    layers = []
    for one, omega in zip(free, waves, strict=True):
        guide, length, variance = (
            px.WhitenedGuide(one["mean"], one["scale"]),
            jnp.exp(one["length"]),
            jnp.exp(one["variance"]),
        )
        if omega is None:
            prior = px.SparseGPPrior(
                kl.Matern(length, variance, nu=CONFIG["nu"]),
                Z=one["points"],
                jitter=CONFIG["jitter"],
            )
            layers.append(px.InducingLayer(prior, guide, one.get("linear")))
        else:
            layers.append(
                px.RandomFeatureLayer(omega, length, variance, guide, one.get("linear"))
            )
    return px.DeepGP(layers)


def fit_stack(
    x, y, kinds, *, weights=CONFIG["inducing"], width=1, linear=True, squash=None
):
    """Learn a stack by its bound. Returns a function that predicts, the last bound per reading, and the stack."""
    free, waves = pieces(x, y, kinds, weights, width)
    if (
        not linear
    ):  # without the linear part, weights of zero would send every place to one number
        for i, one in enumerate(free[:-1]):
            one.pop("linear")
            one |= dict(
                variance=jnp.log(1.0),
                mean=jax.random.normal(
                    jax.random.key(CONFIG["seed"] + 1 + i), one["mean"].shape
                ),
            )
    p = dict(layers=free, noise=jnp.log(CONFIG["noise"]))
    if squash is not None:
        p["shift"] = jnp.array(0.0)
        free[-1]["variance"] = jnp.log(CONFIG["squash_variance"])
    nodes, share = np.polynomial.hermite_e.hermegauss(CONFIG["nodes"])
    rule = GaussHermite(jnp.asarray(nodes), jnp.asarray(share / share.sum()))

    def model(p):
        deep, noise = stack(p["layers"], waves), jnp.exp(p["noise"])
        return deep, px.GaussianLikelihood(noise) if squash is None else Shifted(
            Squashed(noise, *squash), p["shift"]
        )

    def loss(p, key):
        deep, likelihood = model(p)
        if squash is None:
            return -px.deep_gp_elbo(deep, likelihood, x, y, key) / len(y)
        mean, var = (a[0, :, 0] for a in deep.propagate(x, jnp.zeros((1, 1, 0))))
        return -(rule(likelihood, mean, var, y).sum() - deep.kl_divergence()) / len(y)

    adam = optax.adam(
        optax.cosine_decay_schedule(CONFIG["rate"], CONFIG["steps"], CONFIG["last"])
    )

    @jax.jit
    def learn(p, keys):
        def step(carry, key):
            p, state = carry
            value, slope = jax.value_and_grad(loss)(p, key)
            change, state = adam.update(slope, state)
            return (optax.apply_updates(p, change), state), value

        return jax.lax.scan(step, (p, adam.init(p)), keys)

    (p, _), values = learn(
        p, jax.random.split(jax.random.key(CONFIG["seed"] + 100), CONFIG["steps"])
    )
    deep, likelihood = model(p)

    def predict(at):
        """Means and variances of a reading, a row for each way through the stack, and the log-weights of the ways."""
        ways = CONFIG["samples"] if deep.hidden_width else 1
        noise = jax.random.normal(
            jax.random.key(CONFIG["seed"] + 7), (ways, len(at), deep.hidden_width)
        )
        mean, var = (
            np.asarray(a[..., 0])
            for a in eqx.filter_jit(px.DeepGP.propagate)(deep, jnp.asarray(at), noise)
        )
        if squash is None:
            return mean, var + np.exp(p["noise"]), np.full(ways, -np.log(ways))
        f = mean + np.sqrt(var) * nodes[:, None] + float(p["shift"])
        return (
            np.asarray(Squashed(0.0, *squash).share(f)),
            np.full(f.shape, np.exp(p["noise"])),
            np.log(share / share.sum()),
        )

    return (
        predict,
        -float(values[-100:].mean()),
        dict(deep=deep, noise=float(np.exp(p["noise"]))),
    )


class Shifted(eqx.Module):
    """A likelihood of f + shift."""

    base: Squashed
    shift: jax.Array

    def log_prob(self, f, y):
        return self.base.log_prob(f + self.shift, y)


class GaussHermite(eqx.Module):
    """E log p(y | f) for each reading, f normal."""

    nodes: jax.Array
    share: jax.Array

    def __call__(self, likelihood, mean, var, y):
        return self.share @ likelihood.log_prob(
            mean + jnp.sqrt(var) * self.nodes[:, None], y
        )


def fit_exact(x, y):
    """The exact GP, by its evidence."""

    def loss(p):
        return -px.GPPrior(
            kl.Matern(jnp.exp(p[2:]), jnp.exp(p[1]), nu=CONFIG["nu"]), x
        ).log_marginal(y, jnp.exp(p[0]) + CONFIG["jitter"]) / len(y)

    slope, first = (
        jax.jit(jax.value_and_grad(loss)),
        np.log([CONFIG["noise"], 1.0, CONFIG["length"], CONFIG["length"]]),
    )
    p = jnp.asarray(
        minimize(
            lambda p: [np.asarray(a, float) for a in slope(p)],
            first,
            jac=True,
            method="L-BFGS-B",
        ).x
    )
    noise = float(jnp.exp(p[0]))
    known = px.GPPrior(
        kl.Matern(jnp.exp(p[2:]), jnp.exp(p[1]), nu=CONFIG["nu"]), x
    ).condition(y, noise + CONFIG["jitter"])

    def predict(at):
        mean, var = known.predict(jnp.asarray(at))
        return np.asarray(mean)[None], np.asarray(var)[None] + noise, np.zeros(1)

    return predict, -float(loss(p)), dict(noise=noise, length=np.exp(p[2:]).tolist())


def scores(said, y, spread):
    """Average error, log density of a reading (in units of the share), and how often its 90 % range holds."""
    mean, var, share = said
    density = logsumexp(
        share[:, None] - 0.5 * ((y - mean) ** 2 / var + np.log(2 * np.pi * var)), axis=0
    ) - np.log(spread)
    below = np.exp(share) @ np.asarray(ndtr((y - mean) / np.sqrt(var)))
    return dict(
        error=float(abs(np.exp(share) @ mean - y).mean() * spread),
        nats=float(density.mean()),
        inside=float(((below > 0.05) & (below < 0.95)).mean()),
    )


def fit(name, x, ice, **more):
    """`name`: smooth, squashed, or the letters of a stack. Also returns the mean and the spread of the readings."""
    middle, spread = float(ice.mean()), float(ice.std())
    x, y = jnp.asarray(x), jnp.asarray((ice - middle) / spread)
    if name == "smooth":
        got = fit_exact(x, y)
    elif name == "squashed":
        got = fit_stack(x, y, "p", squash=(middle, spread))
    else:
        got = fit_stack(x, y, name, **more)
    return got, middle, spread


def one(name, day, many, more):
    """Fit one model to one map, and score it on the hidden cells."""
    x, ice, at, hidden = readings(day, many)
    start = time.time()
    (predict, bound, rest), middle, spread = fit(name, x, ice, **more)
    took = time.time() - start
    said = scores(predict(at), (hidden - middle) / spread, spread)
    return (
        dict(
            name=name,
            day=day,
            many=many,
            **more,
            bound=bound,
            noise=float(np.sqrt(rest["noise"]) * spread),
            seconds=round(took, 1),
        )
        | said
    )
