"""The numbers of page 8.4: a small network that predicts the water vapour through three numbers, which must not know the angle. Two minutes.

env PYTHONPATH=../../src uv run --no-project --python 3.13 --with-requirements needs.txt python train.py
"""

import json
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from forget import whitened
from steer import SETS, found, regressed
from track import HERE, by_angle, looks, standard

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WIDE, CODE, STEPS = CONFIG["wide"], CONFIG["code"], CONFIG["steps"]


# ---- the dependence of two variables, from their kernel tables, in JAX
def table(z, length):
    """The kernel between all rows of a batch: an RBF, or a product if there is no length."""
    if not length:
        return z @ z.T
    size = (z**2).sum(1)
    far = size[:, None] + size[None] - 2 * z @ z.T
    return jnp.exp(-jnp.maximum(far, 0) / (2 * length**2))


def hsic(K, L, biased):
    """HSIC of a batch: the mean product of the centred tables, or the estimate that is right on average (Song et al., 2012)."""
    n = len(K)
    if biased:
        flat = lambda A: A - A.mean(0) - A.mean(1, keepdims=True) + A.mean()
        return (flat(K) * flat(L)).mean()
    K, L = K * (1 - jnp.eye(n)), L * (1 - jnp.eye(n))
    whole = K.sum() * L.sum() / ((n - 1) * (n - 2))
    return ((K * L).sum() + whole - 2 / (n - 2) * (K.sum(0) @ L.sum(1))) / (n * (n - 3))


def cka(K, L, biased):
    own = [jnp.maximum(hsic(A, A, biased), 1e-8) for A in (K, L)]
    return hsic(K, L, biased) / jnp.sqrt(own[0] * own[1])


PENALTIES = {
    # name: the length of the kernel on the three numbers, and the measure
    "product": (None, hsic),
    "HSIC": (CONFIG["length"], hsic),
    "CKA": (CONFIG["length"], cka),
}


# ---- the network: four channels, 32 units, three numbers, 32 units, water vapour
def start(key):
    sizes = [(4, WIDE), (WIDE, CODE), (CODE, WIDE), (WIDE, 1)]
    return [
        (jax.random.normal(k, size) / size[0] ** 0.5, jnp.zeros(size[1]))
        for k, size in zip(jax.random.split(key, 4), sizes, strict=True)
    ]


def layer(p, x):
    return x @ p[0] + p[1]


def code(p, x):
    return layer(p[1], jnp.tanh(layer(p[0], x)))


def output(p, z):
    return layer(p[3], jnp.tanh(layer(p[2], z)))[:, 0]


@partial(jax.jit, static_argnames=("kind", "batch", "biased"))
def train(kind, batch, biased, price, seed, X, y, s):
    """Adam on the squared error plus `price` times the dependence of the three numbers on the angle, both from the same batch."""
    length, measure = PENALTIES[kind]
    rule = optax.adam(optax.cosine_decay_schedule(CONFIG["rate"], STEPS))
    keys = jax.random.split(jax.random.key(seed), STEPS + 1)

    def loss(p, rows):
        z = code(p, X[rows])
        error = ((output(p, z) - y[rows]) ** 2).mean()
        link = measure(table(z, length), table(s[rows], CONFIG["angle_length"]), biased)
        return error + price * link, (error, link)

    def step(state, key):
        p, memory = state
        rows = jax.random.choice(key, len(X), (batch,), replace=False)
        slope, parts = jax.grad(loss, has_aux=True)(p, rows)
        change, memory = rule.update(slope, memory)
        return (optax.apply_updates(p, change), memory), parts

    p = start(keys[0])
    (p, _), parts = jax.lax.scan(step, (p, rule.init(p)), keys[1:])
    return p, parts


def data(seed):
    """Looks to learn from (first half of the days) and to test on, as in the other pages."""
    d, rng = looks(), np.random.default_rng([CONFIG["seed"], seed])
    late = d["passage"] > d["passage"].max() // 2
    early = ~late & (d["passage"] != CONFIG["shown"])
    a, b = (
        rng.choice(np.flatnonzero(m), n, replace=False)
        for m, n in ((early, CONFIG["learn"]), (late, CONFIG["test"]))
    )
    X = d["heat"][:, SETS["four"]]
    return d, a, b, *whitened(X[a], X[b])


def judged(p, seed):
    """The error of the water vapour, and what a regression finds of the angle in the three numbers."""
    d, a, b, X, Xnew = data(seed)
    y, s = d["water"], np.abs(d["angle"])
    Z, Znew = (np.asarray(code(p, x), float) for x in (X, Xnew))
    guess = np.asarray(output(p, Znew), float) * y[a].std() + y[a].mean()
    few = slice(0, CONFIG["finder"])  # looks that the regression learns from
    held = d["passage"][a][few] > d["passage"].max() // 2 - CONFIG["held"]
    mean, _ = by_angle(guess - y[b], d["angle"][b])
    return dict(
        error=rms(guess - y[b]),
        stripes=float(mean.std()),
        line=found(Z[few], s[a][few], Znew, s[b], "line", held),
        rbf=found(Z[few], s[a][few], Znew, s[b], "rbf", held),
        size=float(Z.std(0).mean()),
    )


def run(kind, price, seed, batch=CONFIG["batch"], biased=False):
    d, a, _, X, _ = data(seed)
    y = standard(d["water"][a])
    s = standard(d["angle"][a])[:, None]
    X, y, s = (jnp.asarray(v, jnp.float32) for v in (X, y, s))
    return train(kind, batch, biased, price, seed, X, y, s)


def estimates(p, batch):
    """The CKA that a batch reports, on average, for the three numbers and the angle: real and shuffled pairs, both ways to estimate it."""
    d, a, _, X, _ = data(0)
    z = jnp.asarray(standard(np.asarray(code(p, X), float)), jnp.float32)
    s = jnp.asarray(standard(d["angle"][a])[:, None], jnp.float32)

    @jax.jit
    def one(key):
        first, second = jax.random.split(key)
        rows = jax.random.choice(first, len(z), (batch,), replace=False)
        K = table(z[rows], CONFIG["length"])
        other = {"real": rows, "shuffled": jax.random.permutation(second, rows)}
        return {
            f"{name}, {way}": cka(
                K, table(s[q], CONFIG["angle_length"]), way == "biased"
            )
            for name, q in other.items()
            for way in ("biased", "unbiased")
        }

    many = jax.lax.map(one, jax.random.split(jax.random.key(0), CONFIG["repeats"]))
    return {k: float(v.mean()) for k, v in many.items()}


def shown(weights):
    """What the regression says about the angle on a pass that nobody learned from, for each network."""
    d, a, _, X, _ = data(0)
    with np.load(HERE / "data/track.npz") as whole:
        new = whole["shown_heat"][whole["shown_good"]][:, SETS["four"]] / 100.0
    old = d["heat"][a][:, SETS["four"]]
    Xnew, few = whitened(old, new)[1], slice(0, CONFIG["finder"])
    s, out = np.abs(d["angle"][a]), {}
    for name, p in weights.items():
        Z, Znew = (np.asarray(code(p, x), float) for x in (X, Xnew))
        m, sd = Z.mean(0), Z.std(0)
        guess = regressed((Z[few] - m) / sd, s[few], (Znew - m) / sd, 1, 1)
        out[name] = np.round(np.clip(guess, 0, 1), 2).tolist()
    return out


if __name__ == "__main__":
    began = time.perf_counter()
    said, kept = dict(prices=CONFIG["prices"], batches=CONFIG["batches"]), {}
    cases = [("CKA", 0, CONFIG["batch"], False)]
    cases += [
        (kind, price, CONFIG["batch"], False)
        for kind, prices in CONFIG["prices"].items()
        for price in prices
    ]
    cases += [
        ("CKA", CONFIG["batch_price"], batch, biased)
        for batch in CONFIG["batches"]
        for biased in (False, True)
    ]
    said["cases"] = {}
    for kind, price, batch, biased in dict.fromkeys(cases):
        name = " | ".join([kind if price else "none", f"{price:g}", str(batch), "biased" if biased else "unbiased"])  # fmt: skip
        got = []
        for seed in range(CONFIG["seeds"]):
            p, parts = run(kind, float(price), seed, batch, biased)
            got.append(judged(p, seed))
            if seed == 0 and batch == CONFIG["batch"] and not biased:
                kept[name] = p, parts
        said["cases"][name] = got
        print(f"{name:28s}", {k: (round(float(np.mean([g[k] for g in got])), 2), round(float(np.std([g[k] for g in got])), 2)) for k in got[0]}, flush=True)  # fmt: skip
    # the two losses during the training, as means over a few steps
    every = CONFIG["every"]
    said["steps"] = {
        name: [np.asarray(v).reshape(-1, every).mean(1).tolist() for v in parts]
        for name, (_, parts) in kept.items()
    }
    said["every"] = every
    said["estimates"] = {
        str(n): estimates(kept[CONFIG["mapped"][0]][0], n) for n in CONFIG["counts"]
    }
    print(said["estimates"])
    said["maps"] = shown({name: kept[name][0] for name in CONFIG["mapped"]})
    said["seconds"] = time.perf_counter() - began
    (HERE / "fits/train.json").write_text(json.dumps(said) + "\n")
    print(round(said["seconds"], 1), "s")
