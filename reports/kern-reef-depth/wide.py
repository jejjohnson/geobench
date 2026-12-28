"""The numbers of page 9.4: networks of one hidden layer, trained to the end, next to the kernels they tend to. Three minutes.

env PYTHONPATH=../../src uv run --no-project --python 3.13 --with-requirements needs.txt python wide.py
"""

import json
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from reef import HERE, logs, reef, scaled, split

from geobench.tutorials.runs import rms, run_jobs
from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)


def kernels(A, B):
    """The arc-cosine kernel (a random first layer) and the tangent kernel (both layers), for infinitely many units."""
    a, b = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
    cosine = np.clip(A @ B.T / a[:, None] / b, -1, 1)
    angle = np.arccos(cosine)
    arc = a[:, None] * b * (np.sin(angle) + (np.pi - angle) * cosine) / (2 * np.pi)
    return arc, arc + A @ B.T * (np.pi - angle) / (2 * np.pi)


def network(weights, x):
    W, a = weights
    return jax.nn.relu(x @ W.T) @ a / jnp.sqrt(len(a))


def tangent(weights, A, B):
    """Inner products of the gradients of the network's output with respect to all its weights."""
    W, a = (np.asarray(w) for w in weights)
    p, q = A @ W.T, B @ W.T
    first = ((p > 0) * a) @ ((q > 0) * a).T * (A @ B.T)
    return (np.maximum(p, 0) @ np.maximum(q, 0).T + first) / len(a)


def fresh(seed, units, inputs):
    """Each unit twice, with opposite signs, so that the network starts at zero."""
    one, two = jax.random.split(jax.random.key(seed))
    W = jax.random.normal(one, (units // 2, inputs))
    a = jax.random.normal(two, (units // 2,))
    return jnp.concatenate([W, W]), jnp.concatenate([a, -a])


@partial(jax.jit, static_argnames="steps")
def train(weights, X, y, size, steps):
    """Plain gradient descent on ½ ‖f(X) − y‖², every sample in every step."""
    loss = lambda w: ((network(w, X) - y) ** 2).sum() / 2

    def step(w, _):
        return jax.tree.map(lambda v, g: v - size * g, w, jax.grad(loss)(w)), None

    return jax.lax.scan(step, weights, length=steps)[0]


def descent(K, y, size, steps):
    """The weights α after so many steps of the same descent on a fixed kernel."""
    values, vectors = np.linalg.eigh(K)
    values = np.maximum(values, 1e-12)
    done = -np.expm1(steps * np.log1p(-size * values)) / values
    return vectors @ (done * (vectors.T @ y))


def prepare(seed):
    use, light, depth, square = reef()
    learn, ask = split(square, seed, CONFIG["samples"])
    values = np.c_[scaled(logs(light), learn), np.ones(len(light))]
    mean, spread = depth[learn].mean(), depth[learn].std()
    X, y, new = values[learn], (depth[learn] - mean) / spread, values[ask]
    # a way through the soundings, from dark to bright water: means of the colours near each place on their main direction
    main = np.linalg.svd(X[:, :-1] - X[:, :-1].mean(0))[2][0]
    main = main * np.sign(main.sum())
    along = X[:, :-1] @ main
    s = np.linspace(*np.quantile(along, [0.02, 0.98]), CONFIG["line"])
    near = np.exp(-(((s[:, None] - along) / CONFIG["smooth"]) ** 2) / 2)
    path = near @ X / near.sum(1, keepdims=True)
    return X, y, new, depth[ask], mean, spread, path, square[learn], along, s


def best_ridge(kernel, X, y, new, truth, spread, mean, square):
    """The ridge from held-out squares, then the error on the test squares."""
    order = np.unique(square)
    fold = np.searchsorted(order, square) % CONFIG["folds"]
    K = kernel(X, X)
    errors = []
    for c in CONFIG["ridges"]:
        miss = np.zeros(len(y))
        for k in range(CONFIG["folds"]):
            a, b = fold != k, fold == k
            miss[b] = K[np.ix_(b, a)] @ np.linalg.solve(K[np.ix_(a, a)] + c * np.eye(a.sum()), y[a]) - y[b]  # fmt: skip
        errors.append(rms(miss))
    c = CONFIG["ridges"][int(np.argmin(errors))]
    guess = kernel(new, X) @ np.linalg.solve(K + c * np.eye(len(y)), y)
    return dict(ridge=c, error=rms(guess * spread + mean - truth))


def job(units, seed):
    """One width and one draw; without a width, the kernels of infinitely many units."""
    began = time.perf_counter()
    X, y, new, truth, mean, spread, path, square, *_ = prepare(seed)
    K = kernels(X, X)[1]
    size = CONFIG["step"] / np.linalg.eigvalsh(K)[-1]
    alpha = descent(K, y, size, CONFIG["steps"])
    limit = kernels(new, X)[1] @ alpha
    score = lambda guess: rms(guess * spread + mean - truth)
    ridge = lambda kernel: best_ridge(kernel, X, y, new, truth, spread, mean, square)
    if units is None:
        result = dict(units=0, seed=seed, error=score(limit), seen=rms(K @ alpha - y) * spread)  # fmt: skip
        result["ridge_arc"] = ridge(lambda a, b: kernels(a, b)[0])
        result["ridge_tangent"] = ridge(lambda a, b: kernels(a, b)[1])
        result["path"] = (kernels(path, X)[1] @ alpha * spread + mean).tolist()
        result["mean"] = rms(mean - truth)
    else:
        start = fresh(seed, units, X.shape[1])
        # single precision: half the time, and far finer than the gaps we look for
        single = lambda v: jnp.asarray(v, jnp.float32)
        end = train(jax.tree.map(single, start), single(X), single(y), single(size), CONFIG["steps"])  # fmt: skip
        guess = np.asarray(network(end, new))
        before, after = tangent(start, X, X), tangent(end, X, X)
        far = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
        result = dict(units=units, seed=seed, error=score(guess), seen=rms(np.asarray(network(end, X)) - y) * spread)  # fmt: skip
        result |= dict(gap=rms(guess - limit) * spread, off=far(before, K), drift=far(after, before))  # fmt: skip
        result["moved"] = float(np.linalg.norm(end[0] - start[0]) / np.linalg.norm(start[0]))  # fmt: skip
        result["ridge_before"] = ridge(partial(tangent, start))
        result["ridge_after"] = ridge(partial(tangent, end))
        result["path"] = (np.asarray(network(end, path)) * spread + mean).tolist()
    result["seconds"] = time.perf_counter() - began
    return result


if __name__ == "__main__":
    began = time.perf_counter()
    # the longest first, so that no core waits at the end
    tasks = [(m, s) for m in (*sorted(CONFIG["units"], reverse=True), None) for s in range(CONFIG["draws"])]  # fmt: skip
    jobs = run_jobs(job, tasks)
    for m in (*CONFIG["units"], 0):
        got = [g for g in jobs if g["units"] == m]
        mean = lambda k: np.mean([g[k]["error"] if isinstance(g[k], dict) else g[k] for g in got]).round(4)  # fmt: skip
        print(m, {k: float(mean(k)) for k in got[0] if k not in ("units", "seed", "path")}, [round(g["error"], 2) for g in got])  # fmt: skip
    # what the first draw looks like along the way through the colours
    _, y, _, _, mean, spread, _, _, along, places = prepare(0)
    said = dict(jobs=jobs, along=along.tolist(), depth=(y * spread + mean).tolist(), path=places.tolist())  # fmt: skip
    said["seconds"] = time.perf_counter() - began
    said["work"] = sum(g["seconds"] for g in jobs)
    (HERE / "fits/wide.json").write_text(json.dumps(said) + "\n")
    print(round(said["seconds"]), "s on several cores;", round(said["work"]), "s in all")  # fmt: skip
