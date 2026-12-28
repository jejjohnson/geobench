"""The numbers of page 9.3: a small network in front of a kernel, learned from held-out squares. Four minutes.

env PYTHONPATH=../../src uv run --no-project --python 3.13 --with-requirements needs.txt python inputs.py
"""

import json
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from reef import CONFIG as REEF
from reef import HERE, logs, reef, scaled, split

from geobench.tutorials.runs import rms, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SCENES = len(read_settings(HERE / "fetch_data.py")["scenes"])
# the input, the dials, and what the training looks at
WAYS = {
    "lengths": ("light", "lengths", True),
    "network": ("light", "network", True),
    "log_lengths": ("logs", "lengths", True),
    "log_network": ("logs", "network", True),
    "seen": ("light", "network", False),
}


# ---- the kernel
def layers(key, sizes):
    return [
        (jax.random.normal(k, (a, b)) / a**0.5, jnp.zeros(b))
        for k, a, b in zip(jax.random.split(key, len(sizes) - 1), sizes, sizes[1:])  # noqa: B905
    ]


def warp(dials, x, kind):
    """What the kernel sees: stretched inputs, or the outputs of a network."""
    if kind == "lengths":
        return x * jnp.exp(dials["stretch"])
    *inner, (W, b) = dials["layers"]
    for V, c in inner:
        x = jnp.tanh(x @ V + c)
    return x @ W + b


def rbf(a, b):
    return jnp.exp(-jnp.maximum((a**2).sum(1)[:, None] + (b**2).sum(1) - 2 * a @ b.T, 0) / 2)  # fmt: skip


def predict(dials, X, y, new, kind):
    A, B = warp(dials, X, kind), warp(dials, new, kind)
    ridge = CONFIG["least_ridge"] + jnp.exp(dials["ridge"])
    return rbf(B, A) @ jnp.linalg.solve(rbf(A, A) + ridge * jnp.eye(len(X)), y)


def fresh(key, inputs, kind):
    ridge = jnp.log(jnp.asarray(CONFIG["ridge"], jnp.float32))
    if kind == "lengths":
        return dict(stretch=jnp.zeros(inputs), ridge=ridge)
    return dict(
        layers=layers(key, (inputs, *CONFIG["hidden"], CONFIG["outputs"])), ridge=ridge
    )


# ---- the training
def halves(key, square, hide):
    """Half of the samples to learn from, the others to ask for, by squares in a random order, and which of the asked ones count."""
    half = len(square) // 2
    batch = min(CONFIG["batch"], half)
    squares, one, other = jax.random.split(key, 3)
    order = jnp.argsort(jax.random.uniform(squares, (REEF["squares"],))[square])
    learn = jax.random.permutation(one, order[:half])[:batch]
    if not hide:
        return learn, learn, jnp.ones(batch, bool)
    ask = jax.random.permutation(other, order[half:])[:batch]
    # the square at the cut lies on both sides, so we don't ask for it
    return learn, ask, square[ask] != square[order[half - 1]]


def miss(dials, key, X, y, square, kind, hide):
    """The mean squared error at the samples that count, learned from the first half."""
    learn, ask, counts = halves(key, square, hide)
    errors = predict(dials, X[learn], y[learn], X[ask], kind) - y[ask]
    return (counts * errors**2).sum() / counts.sum()


def adam(kind):
    rate = CONFIG["rate"][kind]
    return optax.adam(optax.cosine_decay_schedule(rate, CONFIG["steps"]))


@partial(jax.jit, static_argnames=("kind", "hide", "steps"))
def train(state, start, key, X, y, square, kind, hide, steps):
    """Adam, from step `start`. The state is the dials and the memory of the optimiser."""

    def step(state, number):
        dials, memory = state
        change = jax.grad(miss)(dials, jax.random.fold_in(key, number), X, y, square, kind, hide)  # fmt: skip
        move, memory = adam(kind).update(change, memory)
        return (optax.apply_updates(dials, move), memory), None

    return jax.lax.scan(step, state, start + jnp.arange(steps))[0]


def stretches(dials, X):
    """How much longer a small step gets in the network, in its best and its worst direction, at each sample."""
    slope = jax.vmap(jax.jacobian(lambda x: warp(dials, x[None], "network")[0]))(X)
    sizes = np.linalg.svd(np.asarray(slope), compute_uv=False)
    return sizes[:, 0], sizes[:, 1]


def prepare(seed, samples):
    use, light, depth, square = reef()
    learn, ask = split(square, seed, samples)
    return use, light, depth, square, learn, ask


def job(way, samples, seed, shots):
    """One way, on one draw. With `shots`, also what it looks like after a few steps, and a map."""
    began = time.perf_counter()
    of, kind, hide = WAYS[way]
    use, light, depth, square, learn, ask = prepare(seed, samples)
    form = logs if of == "logs" else (lambda v: v)
    values = scaled(form(light), learn)
    mean, spread = depth[learn].mean(), depth[learn].std()
    put = lambda v: jnp.asarray(v, jnp.float32)
    X, y, new = put(values[learn]), put((depth[learn] - mean) / spread), put(values[ask])  # fmt: skip
    first, key = jax.random.split(jax.random.key(seed))
    dials = fresh(first, X.shape[1], kind)
    state = (dials, adam(kind).init(dials))
    guess = lambda d, x: np.asarray(predict(d, X, y, x, kind)) * spread + mean
    at, curve = 0, []
    for stop in CONFIG["shots"] if shots else [CONFIG["steps"]]:
        if stop > at:
            state = train(state, at, key, X, y, put(square[learn]).astype(int), kind, hide, stop - at)  # fmt: skip
            at = stop
        dials = state[0]
        seen, hidden = rms(guess(dials, X) - depth[learn]), rms(guess(dials, new) - depth[ask])  # fmt: skip
        curve.append(dict(step=stop, seen=seen, hidden=hidden))
        if shots:
            curve[-1]["sees"] = np.round(np.asarray(warp(dials, X, kind)), 4).tolist()
    result = dict(way=way, samples=samples, seed=seed, error=hidden, seen=seen, ridge=float(CONFIG["least_ridge"] + jnp.exp(dials["ridge"])))  # fmt: skip
    # the same places on another day, with the scaling of the first day
    others = []
    for day in range(1, SCENES):
        v = form(reef(day)[1])
        v = (v - form(light)[learn].mean(0)) / form(light)[learn].std(0)
        others.append(rms(guess(dials, put(v[ask])) - depth[ask]))
    result["other_days"] = others
    if kind == "network":
        big, small = stretches(dials, X)
        result["stretch"] = [float(np.quantile(big, q)) for q in (0.05, 0.5, 0.95)]
        result["flat"] = float(np.median(big / np.maximum(small, 1e-9)))
    result["seconds"] = time.perf_counter() - began
    if shots:
        result["curve"] = curve
        cells = put(values)
        parts = [guess(dials, cells[i : i + 5000]) for i in range(0, len(cells), 5000)]
        result["map"] = np.round(np.concatenate(parts), 2).tolist()
    return result


if __name__ == "__main__":
    began = time.perf_counter()
    main = CONFIG["main"]
    tasks = [(way, main, 0, True) for way in WAYS]
    tasks += [
        (way, n, seed, False)
        for n in CONFIG["samples"]
        for way in WAYS
        for seed in range(CONFIG["draws"])
    ]
    jobs = run_jobs(job, tasks)
    # two rules without a kernel: the mean, and a straight line on the logarithms
    simple = []
    for n in CONFIG["samples"]:
        for seed in range(CONFIG["draws"]):
            _, light, depth, square, learn, ask = prepare(seed, n)
            A = np.c_[scaled(logs(light), learn), np.ones(len(light))]
            slope = np.linalg.lstsq(A[learn], depth[learn], rcond=None)[0]
            simple.append(dict(samples=n, seed=seed, mean=rms(depth[ask] - depth[learn].mean()), line=rms(A[ask] @ slope - depth[ask])))  # fmt: skip
    said = dict(shown=jobs[: len(WAYS)], jobs=jobs[len(WAYS) :], simple=simple)
    for n in CONFIG["samples"]:
        print(n, {k: round(np.mean([s[k] for s in simple if s["samples"] == n]), 2) for k in ("mean", "line")})  # fmt: skip
        for way in WAYS:
            got = [g for g in said["jobs"] if (g["way"], g["samples"]) == (way, n)]
            each = np.array([g["error"] for g in got])
            print("  ", way, each.mean().round(3), "seen", np.mean([g["seen"] for g in got]).round(3), "other days", np.mean([g["other_days"] for g in got], 0).round(2), "stretch", np.mean([g["stretch"] for g in got], 0).round(2) if "stretch" in got[0] else "", each.round(2))  # fmt: skip
    said["seconds"] = time.perf_counter() - began
    said["work"] = sum(g["seconds"] for g in jobs)
    (HERE / "fits/inputs.json").write_text(json.dumps(said) + "\n")
    print(round(said["seconds"]), "s on several cores;", round(said["work"]), "s in all")  # fmt: skip
