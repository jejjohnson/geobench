"""The cases, a deep GP with what passes between its two layers, and the rivals."""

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
from scipy.spatial import cKDTree

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
FIVE = 5 / 1440  # days


def cases(station, every=CONFIG["every"]):
    """What the last hour looked like (now, mean, log spread), the clearness in one hour, and the day of the year by the sun, not by UTC."""
    with np.load(HERE / "data/sun.npz") as file:
        clear, first = (
            file[station] / 1000.0,
            float(file[f"{station}_first"]) / 1440
            + float(file[f"{station}_place"][1]) / 360,
        )
    clear[clear < 0] = np.nan
    hour = CONFIG["hour"]
    last = np.lib.stride_tricks.sliding_window_view(clear, hour)[
        :-hour
    ]  # each ends at `now`, an hour before `later`
    later, day = (
        clear[2 * hour - 1 :],
        first + FIVE * np.arange(hour - 1, len(clear) - hour),
    )
    kept = (
        np.isfinite(last).all(1)
        & np.isfinite(later)
        & (np.arange(len(last)) % every == 0)
    )
    last = last[kept]
    return (
        np.stack(
            [last[:, -1], last.mean(1), np.log(last.std(1) + CONFIG["still"])], -1
        ),
        later[kept],
        day[kept],
    )


def halves(station):
    """The cases of every second week for the fits, and the others for the scores, both scaled by the first half.

    The weeks change at night, so no case has its last hour in one week and the reading in the next.
    """
    x, y, day = cases(station)
    learn = (day // 7).astype(int) % 2 == 0
    scale = dict(
        x=(x[learn].mean(0), x[learn].std(0)), y=(y[learn].mean(), y[learn].std())
    )
    x, y = (x - scale["x"][0]) / scale["x"][1], (y - scale["y"][0]) / scale["y"][1]
    return x[learn], y[learn], x[~learn], y[~learn], scale


def first_numbers(x, layers, waves, points, seed):
    """Fixed frequencies (or None) of each layer, and the free numbers of the model."""
    count, key = CONFIG["inducing"], jax.random.key(seed)
    chosen = jnp.asarray(kmeans2(np.asarray(x), count, minit="++", seed=seed)[0])
    direction = jnp.asarray(np.linalg.svd(np.asarray(x), full_matrices=False)[2][:1].T)
    inner = jnp.linspace(*CONFIG["inner_reach"], CONFIG["inner_points"])[:, None]
    free, omegas = [], []
    for i in range(layers):
        last, at = i == layers - 1, chosen if i == 0 else inner
        D, many = at.shape[1], count if waves else len(at)
        one = dict(
            length=jnp.full(D, jnp.log(CONFIG["length"])),
            variance=jnp.log(1.0 if last else CONFIG["inner_variance"]),
        )
        one |= dict(
            mean=jnp.zeros((1, many)),
            scale=(1.0 if last else CONFIG["inner_scale"]) * jnp.eye(many)[None],
        )
        if waves:
            unit = kl.Matern(1.0, 1.0, nu=CONFIG["nu"])
            omegas.append(
                px.RandomFeatureLayer.init(
                    jax.random.fold_in(key, i), unit, D, 1, num_features=many // 2
                ).frequencies
            )
        else:
            one["points"] = at
            omegas.append(None)
        if not last:
            one["linear"] = direction
        free.append(one)
    p = dict(layers=free, noise=jnp.log(CONFIG["noise"]))
    if points is not None:
        p |= dict(points=points.points, logits=points.logits)
    return p, omegas


def stack(free, omegas):
    layers = []
    for one, omega in zip(free, omegas, strict=True):
        guide, length, variance = (
            px.WhitenedGuide(one["mean"], one["scale"]),
            jnp.exp(one["length"]),
            jnp.exp(one["variance"]),
        )
        if omega is None:
            layers.append(
                px.InducingLayer(
                    px.SparseGPPrior(
                        kl.Matern(length, variance, nu=CONFIG["nu"]),
                        Z=one["points"],
                        jitter=CONFIG["jitter"],
                    ),
                    guide,
                    one.get("linear"),
                )
            )
        else:
            layers.append(
                px.RandomFeatureLayer(omega, length, variance, guide, one.get("linear"))
            )
    return px.DeepGP(layers)


def mean_of_logs(deep, likelihood, x, y, points, log_weights, many):
    """The bound of a deep GP, with fixed points and weights for the average over the hidden number."""
    mean, var = (a[..., 0] for a in deep.propagate(x, points[:, None]))
    each = -0.5 * ((y - mean) ** 2 + var) / likelihood.noise_var - 0.5 * jnp.log(
        2 * jnp.pi * likelihood.noise_var
    )
    return many / len(y) * (jnp.exp(log_weights) @ each).sum() - deep.kl_divergence()


# name: (layers, what passes between them, what is averaged)
KINDS = {
    "one_mean": (1, None, "logs"),
    "one_log": (1, None, "densities"),
    "samples_mean": (2, "samples", "logs"),
    "points_mean": (2, "points", "logs"),
    "samples_log": (2, "samples", "densities"),
    "points_log": (2, "points", "densities"),
    "waves_log": (
        2,
        "points",
        "densities",
    ),  # as the one before, with random waves in both layers
}


def fit(kind, x, y, spread, *, ways=CONFIG["ways"], weight=1.0, seed=0):
    """Learn a model. Returns the stack, the noise variance, and the points and log-weights that go with it (or None)."""
    layers, between, averaged = KINDS[kind]
    x, y, many = jnp.asarray(x), jnp.asarray(y), len(y)
    learned = (
        px.SigmaPoints.init(jax.random.key(seed + 1), ways, layers - 1)
        if between == "points" and averaged == "densities"
        else None
    )
    nodes, share = np.polynomial.hermite_e.hermegauss(ways)
    nodes, share = (
        jnp.asarray(nodes)[:, None],
        jnp.log(jnp.asarray(share / share.sum())),
    )
    p, omegas = first_numbers(x, layers, kind.startswith("waves"), learned, seed)
    floor = (CONFIG["floor"] / spread) ** 2

    def loss(p, key):
        chosen, drawn = jax.random.split(key)
        rows = jax.random.choice(chosen, many, (CONFIG["batch"],), replace=False)
        deep, likelihood, a, b = (
            stack(p["layers"], omegas),
            px.GaussianLikelihood(jnp.exp(p["noise"]) + floor),
            x[rows],
            y[rows],
        )
        if averaged == "logs" and between == "points":
            value = mean_of_logs(deep, likelihood, a, b, nodes, share, many)
        elif averaged == "logs":
            value = px.deep_gp_elbo(
                deep,
                likelihood,
                a,
                b,
                drawn,
                num_samples=ways if layers == 2 else 1,
                num_data=many,
            )
        elif learned is not None:
            value = px.deep_sigma_point_objective(
                deep,
                px.SigmaPoints(p["points"], p["logits"]),
                likelihood,
                a,
                b,
                beta=weight,
                num_data=many,
            )
        else:
            noise = jax.random.normal(
                drawn, (ways if layers == 2 else 1, len(b), deep.hidden_width)
            )
            value = (
                many / len(b) * deep.log_predictive(a, b, noise, likelihood).sum()
                - weight * deep.kl_divergence()
            )
        return -value / many

    adam = optax.adam(
        optax.cosine_decay_schedule(CONFIG["rate"], CONFIG["steps"], CONFIG["last"])
    )

    @jax.jit
    def learn(p, keys):
        def step(carry, key):
            value, slope = jax.value_and_grad(loss)(carry[0], key)
            change, state = adam.update(slope, carry[1])
            return (optax.apply_updates(carry[0], change), state), value

        return jax.lax.scan(step, (p, adam.init(p)), keys)

    (p, _), values = learn(
        p, jax.random.split(jax.random.key(seed + 100), CONFIG["steps"])
    )
    if learned is not None:
        between = (p["points"], jax.nn.log_softmax(p["logits"]))
    elif between == "points":
        between = (nodes, share)
    else:
        between = None
    return (
        stack(p["layers"], omegas),
        float(jnp.exp(p["noise"]) + floor),
        between,
        -float(values[-200:].mean()),
    )


def predict(deep, noise, between, at):
    """Means and variances of the clearness, a row for each way through the stack, and the log-weights of the ways."""
    if between is None:
        ways = CONFIG["draws"] if deep.hidden_width else 1
        points, share = (
            jax.random.normal(
                jax.random.key(CONFIG["thrown"]), (ways, len(at), deep.hidden_width)
            ),
            np.full(ways, -np.log(ways)),
        )
    else:
        points, share = between[0][:, None], np.asarray(between[1])
    mean, var = (
        np.asarray(a[..., 0])
        for a in eqx.filter_jit(px.DeepGP.propagate)(deep, jnp.asarray(at), points)
    )
    return mean, var + noise, share


def analogs(x, y, at, spread):
    """What happened after the most similar cases, as a mixture with equal weights."""
    mean = y[cKDTree(x).query(at, CONFIG["analogs"])[1]].T
    return (
        mean,
        np.full(mean.shape, (CONFIG["width"] / spread) ** 2),
        np.full(len(mean), -np.log(len(mean))),
    )


def scores(said, y, spread):
    """Log score and CRPS in units of the clearness, the error of the mean, and where each reading is in its forecast."""
    mean, var, share = said
    density = logsumexp(
        share[:, None] - 0.5 * ((y - mean) ** 2 / var + np.log(2 * np.pi * var)), axis=0
    ) - np.log(spread)
    grid = np.linspace(*CONFIG["grid"])
    below = sum(
        np.exp(s) * np.asarray(ndtr((grid - m[:, None]) / np.sqrt(v)[:, None]))
        for s, m, v in zip(share, mean, var, strict=True)
    )
    crps = (
        ((below - (grid >= y[:, None])) ** 2).sum(1).mean()
        * (grid[1] - grid[0])
        * spread
    )
    place = np.exp(share) @ np.asarray(ndtr((y - mean) / np.sqrt(var)))
    ranks = np.histogram(place, np.linspace(0, 1, 21))[0] / len(y)
    inside = [
        float(((place > (1 - q) / 2) & (place < (1 + q) / 2)).mean())
        for q in (0.5, 0.9)
    ]
    return dict(
        nats=float(density.mean()),
        crps=float(crps),
        error=float(abs(np.exp(share) @ mean - y).mean() * spread),
        half=inside[0],
        most=inside[1],
        ranks=ranks.round(5).tolist(),
    )


def one(kind, station, seed, more):
    """Fit one model to one station, and score it on the weeks that were left out."""
    x, y, at, hidden, scale = halves(station)
    spread, start = scale["y"][1], time.time()
    if kind == "analogs":
        said, bound, noise = analogs(x, y, at, spread), None, CONFIG["width"]
    else:
        deep, noise, between, bound = fit(kind, x, y, spread, seed=seed, **more)
        said, noise = predict(deep, noise, between, at), float(np.sqrt(noise) * spread)
    took = time.time() - start
    return dict(
        kind=kind,
        station=station,
        seed=seed,
        **more,
        cases=len(y),
        hidden=len(hidden),
        bound=bound,
        noise=noise,
        seconds=round(took, 1),
    ) | scores(said, hidden, spread)
