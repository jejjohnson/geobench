"""The search for the source with a small number of runs, by each rule, from the same first runs."""

import jax
import jax.numpy as jnp
import numpy as np
from misfit import OWN, SPOTS, as_row, compare
from model import bound, doubt, fit, improvement, path, predict
from ocean import simulate
from scipy.optimize import minimize
from scipy.stats import qmc

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LEAST, MOST = np.array(CONFIG["least"]), np.array(CONFIG["most"])
FIRST, LAST = CONFIG["first"], CONFIG["runs"]
RULES = dict(improvement=improvement, bound=bound, doubt=doubt)
scaled = lambda u: LEAST + (MOST - LEAST) * np.asarray(u)


class Runs:
    """The runs so far: places in the unit box, waves, and what the comparison says."""

    def __init__(self):
        self.X, self.waves, self.said = np.full((LAST, 4), 9.0), [], np.zeros((LAST, 3))
        self.X[:, 0] += 9.0 * np.arange(LAST)  # free rows are far away

    def add(self, u):
        if len(self.waves) < LAST:
            n = len(self.waves)
            self.waves.append(np.asarray(simulate(scaled(u), "near", SPOTS), float))
            self.X[n], self.said[n] = u, np.asarray(compare(self.waves[-1]))
        return self.said[len(self.waves) - 1, 0]

    def table(self):
        n = len(self.waves)
        y = self.said[:n, 0]
        spread = (y.mean(), y.std())
        return (
            jnp.asarray(self.X),
            jnp.asarray(np.r_[(y - spread[0]) / spread[1], np.zeros(LAST - n)]),
            jnp.arange(LAST) < n,
            spread,
        )

    def best(self):
        return self.X[self.said[: len(self.waves), 0].argmin()]


def places(rng, best):
    """Candidates for the next run: everywhere, and around the best one."""
    near = [best + w * rng.normal(size=(CONFIG["near"], 4)) for w in CONFIG["widths"]]
    return np.clip(np.concatenate([rng.random((CONFIG["anywhere"], 4)), *near]), 0, 1)


predicted, drawn = jax.jit(predict), jax.jit(path)


def by_rule(runs, rng, rule):
    start = None
    while len(runs.waves) < LAST:
        X, y, there, _ = runs.table()
        start = fit(X, y, there, *(() if start is None else (start,)))
        at = places(rng, runs.best())
        mean, sd = predicted(start, X, y, there, at)
        runs.add(at[int(jnp.argmax(RULES[rule](mean, sd, y[there].min())))])


def by_draw(runs, rng, batch):
    """Thompson's rule: the minimum of a draw. Several draws make a batch of runs that can go side by side."""
    start = None
    while len(runs.waves) < LAST:
        X, y, there, _ = runs.table()
        start = fit(X, y, there, *(() if start is None else (start,)))
        at = places(rng, runs.best())
        chosen = [
            int(
                jnp.argmin(
                    drawn(
                        start, X, y, there, at, jax.random.key(int(rng.integers(2**31)))
                    )
                )
            )
            for _ in range(batch)
        ]
        for k in chosen:
            runs.add(at[k])


@jax.jit
def _shares(flats, X, Y, there, at, parts, key):
    """Draws of the share that is missed, (draws, candidates), from a GP for each part of the waves."""
    mean, sd = jax.vmap(lambda f, y: predict(f, X, y, there, at), (0, 1))(flats, Y)
    c = mean + sd * jax.random.normal(key, (CONFIG["draws"], *mean.shape))
    c = c * parts["sd"][:, None] + parts["mean"][:, None]
    with_y, itself = (
        parts["my"] + jnp.einsum("k,skn->sn", parts["Vy"], c),
        parts["mm"] + 2 * jnp.einsum("k,skn->sn", parts["Vm"], c) + (c**2).sum(1),
    )
    return jnp.sqrt(jnp.maximum(1 - jnp.maximum(with_y, 0) ** 2 / itself, 0))


def by_waves(runs, rng):
    """Emulate the waves and not the share: their first principal components have a GP each, and the share follows from them."""
    K = CONFIG["parts"]
    flats = [None] * K
    while len(runs.waves) < LAST:
        n = len(runs.waves)
        X, _, there, _ = runs.table()
        slower = runs.said[runs.said[:n, 0].argmin(), 2]
        size = np.prod(scaled(runs.X[:n])[:, 2:], 1)[:, None] / np.prod(
            (LEAST + MOST)[2:] / 2
        )  # waves for the same moment
        W = np.stack([as_row(w, slower) for w in runs.waves]) / size
        m = W.mean(0)
        V = np.linalg.svd(W - m, full_matrices=False)[2][:K]
        C = (W - m) @ V.T
        parts = dict(
            mean=C.mean(0), sd=C.std(0), my=m @ OWN, mm=m @ m, Vy=V @ OWN, Vm=V @ m
        )
        Y = jnp.asarray(
            np.concatenate([(C - parts["mean"]) / parts["sd"], np.zeros((LAST - n, K))])
        )
        flats = [
            fit(X, Y[:, k], there, *(() if f is None else (f,)))
            for k, f in enumerate(flats)
        ]
        at = places(rng, runs.best())
        shares = _shares(
            jnp.stack(flats),
            X,
            Y,
            there,
            at,
            parts,
            jax.random.key(int(rng.integers(2**31))),
        )
        gain = jnp.maximum(runs.said[:n, 0].min() - shares, 0).mean(0)
        runs.add(at[int(jnp.argmax(gain))])


def by_simplex(runs, rng):
    """Nelder and Mead, from the best first run, and from a new place when it stops."""
    start = runs.best()
    while len(runs.waves) < LAST:
        minimize(
            lambda u: runs.add(np.clip(u, 0, 1)),
            start,
            method="Nelder-Mead",
            options=dict(
                maxfev=LAST - len(runs.waves),
                xatol=CONFIG["close"]["place"],
                fatol=CONFIG["close"]["value"],
                initial_simplex=np.clip(
                    start
                    + CONFIG["simplex"]
                    * np.r_[[np.zeros(4)], np.eye(4) * np.where(start > 0.5, -1, 1)],
                    0,
                    1,
                ),
            ),
        )
        start = rng.random(4)


def search(rule, seed):
    """The places in the unit box, (runs, 4), and what the comparison said, (runs, 3)."""
    rng, runs = np.random.default_rng([seed, 7]), Runs()
    spread = qmc.Sobol(4, seed=seed).random_base2(int(np.ceil(np.log2(LAST))))
    for u in spread[: LAST if rule == "grid" else FIRST]:
        runs.add(u)
    if rule in RULES:
        by_rule(runs, rng, rule)
    elif rule in ("draw", "draws"):
        by_draw(runs, rng, CONFIG["batch"] if rule == "draws" else 1)
    elif rule == "waves":
        by_waves(runs, rng)
    elif rule == "simplex":
        by_simplex(runs, rng)
    return dict(
        rule=rule,
        seed=seed,
        best=round(runs.said[:, 0].min(), 4),
        place=runs.X.tolist(),
        said=runs.said.tolist(),
    )
