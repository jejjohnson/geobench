"""The fits of tutorial 19.3: a flow as the law of the marks, against simpler laws.

pixi run dvc repro reports/xev-permian-marks/dvc.yaml:fit_flow_marks
"""

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from flows import average, flow_laws, simple_laws
from plumes import ENDS, HERE, flights_of, windy_flights
from scipy import stats

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def split(flight, rng):
    """The part each mark is in, whole flights together, about as many marks in each."""
    sizes = np.bincount(flight)
    order = np.argsort(-sizes + rng.random(len(sizes)))
    part, full = np.zeros(len(sizes), int), np.zeros(CONFIG["folds"])
    for j in order:
        part[j] = full.argmin()
        full[part[j]] += sizes[j]
    return part[flight]


def hidden(y, flight, rng, runs, some=None):
    """The gain of each law over the normal one on hidden flights, in nats a mark.

    Args:
        y: The logarithms of the marks, a row for each.
        flight: The flight of each.
        rng: For the parts and the checks.
        runs: How often every fit is repeated.
        some: The marks that a second score is about.
    """
    K, N = CONFIG["folds"], len(y)
    part = split(flight, rng)
    x = jnp.asarray((y - y.mean(0)) / y.std(0), jnp.float32)
    away = np.tile(part == np.arange(K)[:, None], (runs, 1))
    check = ~away & (rng.random((K * runs, N)) < CONFIG["check"])
    data = (
        x,
        jnp.asarray(~away & ~check, jnp.float32),
        jnp.asarray(check, jnp.float32),
        jax.random.split(jax.random.key(int(rng.integers(2**31))), K * runs),
    )
    laws, which = simple_laws(*data, CONFIG["parts"])
    laws = laws | {"flow": flow_laws(*data)[2]}
    counts = np.bincount(flight)
    again = rng.integers(0, len(counts), (CONFIG["redrawn"], len(counts)))
    # each mark is scored in the fold that didn't see it
    logp = {
        k: np.array([np.asarray(v)[r * K + part, np.arange(N)] for r in range(runs)])
        for k, v in laws.items()
    }
    out = dict(parts=[CONFIG["parts"][i] for i in np.asarray(which)])
    for name in ("mixture", "flow"):
        gain = logp[name].astype(float) - logp["normal"]
        by = np.bincount(flight, gain.mean(0))
        out[name] = dict(
            runs=gain.mean(1).tolist(),
            gain=float(gain.mean()),
            range=np.quantile(by[again].sum(1) / counts[again].sum(1), ENDS).tolist(),
        )
        if some is not None:
            out[name]["some"] = float(gain[:, some].mean())
    by = np.bincount(flight, (logp["flow"].astype(float) - logp["mixture"]).mean(0))
    out["flow_over_mixture"] = np.quantile(
        by[again].sum(1) / counts[again].sum(1), ENDS
    ).tolist()
    print(out)
    return out


def final(y, rng):
    """One flow fitted to all marks but those of the check, with its layers."""
    middle, wide = y.mean(0), y.std(0)
    x = jnp.asarray((y - middle) / wide, jnp.float32)
    check = rng.random(len(y)) < CONFIG["check"]
    data = (
        x,
        jnp.asarray(~check[None], jnp.float32),
        jnp.asarray(check[None], jnp.float32),
        jax.random.split(jax.random.key(int(rng.integers(2**31))), 1),
    )
    best, static, logp = flow_laws(*data)
    flow = eqx.combine(jax.tree.map(lambda a: a[0], best), static)
    print("nats a mark where it has learned", float(average(logp[0], ~check)))
    return flow, middle, wide


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    autumn, _ = flights_of("2019")
    later, _ = flights_of("2020_2021")
    spring, _ = windy_flights()
    n = len(spring)
    lengths = spring.length.to_numpy()
    spread = lengths + CONFIG["step"] * (rng.random(n) - 0.5)
    pair = np.log(np.c_[spring.mass.to_numpy(), spread])
    short = lengths < CONFIG["longest"]
    rate = np.log(autumn.rate.to_numpy())[:, None]

    scores = {
        "rate": hidden(rate, autumn.flight_id.to_numpy(), rng, CONFIG["runs"]),
        "mass": hidden(pair[:, :1], spring.flight_id.to_numpy(), rng, CONFIG["runs"]),
        "pair": hidden(pair, spring.flight_id.to_numpy(), rng, CONFIG["runs"], short),
    }

    # the tail: what a flow says about sizes that it has hardly seen
    flow, middle, wide = final(rate, rng)
    grid = np.linspace(*CONFIG["tail_grid"])
    dens = np.exp(
        np.asarray(flow.log_prob(jnp.asarray((grid[:, None] - middle) / wide)))
    )
    up = np.cumsum(dens) / dens.sum()
    beyond = {
        "flow": [float(1 - np.interp(np.log(v), grid, up)) for v in CONFIG["above"]],
        "lognormal": [
            float(stats.norm.sf(np.log(v), rate.mean(), rate.std()))
            for v in CONFIG["above"]
        ],
    }
    # and one layer in one dimension is a mixture of normals
    out_flow = jax.vmap(flow.bijection.inverse)(
        jnp.asarray((grid[:, None] - middle) / wide)
    )

    # the pair: the density of each law on a grid, and the marks layer by layer
    flow2, middle2, wide2 = final(pair, rng)
    x = (pair - middle2) / wide2
    layers = flow2.bijection.bijection.bijection
    now, path = jnp.asarray(x, jnp.float32), [x]
    for k in range(jax.tree.leaves(eqx.filter(layers, eqx.is_array))[0].shape[0]):
        layer = jax.tree.map(lambda a, k=k: a[k] if eqx.is_array(a) else a, layers)
        now = jax.vmap(layer.transform)(now)
        path.append(np.asarray(now))
    whole = jax.vmap(flow2.bijection.inverse)(jnp.asarray(x, jnp.float32))
    if np.abs(np.asarray(whole) - path[-1]).max() > 1e-3:
        raise ValueError("the layers one by one aren't the flow")
    G, margin = CONFIG["grid"], CONFIG["margin"]
    axes = [
        np.linspace(x[:, d].min() - margin, x[:, d].max() + margin, G) for d in (0, 1)
    ]
    square = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
    points = jnp.asarray(np.r_[x, square], jnp.float32)
    use = np.r_[np.ones(n), np.zeros(len(square))]
    check = (rng.random(len(use)) < CONFIG["check"]) * use
    laws, which = simple_laws(
        points,
        jnp.asarray((use - check)[None], jnp.float32),
        jnp.asarray(check[None], jnp.float32),
        jax.random.split(jax.random.key(CONFIG["seed"]), 1),
        CONFIG["parts"],
    )
    maps = {k: np.asarray(v)[0, n:].reshape(G, G).tolist() for k, v in laws.items()}
    maps["flow"] = np.asarray(flow2.log_prob(points[n:])).reshape(G, G).tolist()

    # how far from round the marks are after each layer
    def shape(z):
        return [
            float(np.abs(stats.skew(z, axis=0)).max()),
            float(np.corrcoef(z.T)[0, 1]),
        ]

    drawn = np.asarray(flow2.sample(jax.random.key(CONFIG["seed"]), (n,)))
    fit = dict(
        scores=scores,
        marks=dict(rate=len(rate), pair=n, short=int(short.sum())),
        skew={
            "rate": float(stats.skew(rate[:, 0])),
            "mass": float(stats.skew(pair[:, 0])),
        },
        beyond=beyond,
        found={
            "2019": [int((autumn.rate > v).sum()) for v in CONFIG["above"]],
            "later": [int((later.rate > v).sum()) for v in CONFIG["above"]],
        },
        curve=dict(
            grid=grid[::10].tolist(),
            flow=(dens / wide[0])[::10].tolist(),
            left=(1 - up)[::10].tolist(),
        ),
        bent=np.asarray(out_flow)[::10, 0].tolist(),
        middle=middle2.tolist(),
        wide=wide2.tolist(),
        rate_middle=float(middle[0]),
        rate_wide=float(wide[0]),
        axes=[a.tolist() for a in axes],
        maps=maps,
        mixture_parts=CONFIG["parts"][int(which[0])],
        path=[np.round(p, 3).tolist() for p in path],
        round=[shape(p) for p in path],
        drawn=np.round(drawn, 3).tolist(),
        drawn_long=float(
            (np.exp(drawn[:, 1] * wide2[1] + middle2[1]) > CONFIG["longest"]).mean()
        ),
        real_long=float((~short).mean()),
    )
    (HERE / "fits/flow_marks.json").write_text(json.dumps(fit, default=float))
    for k in ("skew", "beyond", "found", "mixture_parts", "round", "drawn_long"):
        print(k, fit[k])


if __name__ == "__main__":
    main()
