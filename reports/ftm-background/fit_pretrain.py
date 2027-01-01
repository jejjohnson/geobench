"""Tutorial 14.5: a network that learns the background on simulated pixels first and on a few real ones after."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from ground import linear, load
from light import save
from surfaces import Simulator, library

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


class Guess(eqx.Module):
    """The bands of methane from the free ones, both without the brightness of the pixel, which is put back."""

    net: eqx.nn.MLP
    low: jax.Array
    wide: jax.Array
    mean: jax.Array
    spread: jax.Array

    def __call__(self, x):
        level = x.mean()
        return level + self.mean + self.spread * self.net(jnp.append((x - level - self.low) / self.wide, level))


def begin(x, y, seed):
    """An untrained network that knows the mean and the spread of its first pixels."""
    flat, out = x - x.mean(1, keepdims=True), y - x.mean(1, keepdims=True)
    net = eqx.nn.MLP(x.shape[1] + 1, y.shape[1], CONFIG["width"], CONFIG["depth"], jnp.tanh, key=jax.random.key(seed))
    floor = lambda v: jnp.asarray(np.maximum(v, CONFIG["narrowest"]))
    return Guess(net, jnp.asarray(flat.mean(0)), floor(flat.std(0)), jnp.asarray(out.mean(0)), floor(out.std(0)))


def train(model, x, y, steps, rate, seed, tested=None):
    """Adam on the squared error. A fifth of the pixels only says when it was best."""
    order = np.random.default_rng(seed).permutation(len(x))
    away, used = order[: max(len(x) // CONFIG["aside"]["one_in"], 2)], order[max(len(x) // CONFIG["aside"]["one_in"], 2) :]
    x, y = jnp.asarray(x), jnp.asarray(y)
    arrays, rest = eqx.partition(model, eqx.is_inexact_array)
    fixed = lambda m: (m.low, m.wide, m.mean, m.spread)
    tool = optax.chain(optax.clip_by_global_norm(CONFIG["steepest"]), optax.adam(optax.cosine_decay_schedule(rate, steps)))

    def loss(arrays, rows):
        m = eqx.combine(arrays, rest)
        frozen = eqx.tree_at(fixed, m, tuple(map(jax.lax.stop_gradient, fixed(m))))
        return jnp.mean((jax.vmap(frozen)(x[rows]) - y[rows]) ** 2)

    @jax.jit
    def run(arrays, state):
        def step(carry, key):
            arrays, state, best, low = carry
            rows = jnp.asarray(used)[jax.random.randint(key, (min(CONFIG["batch"], 4 * len(used)),), 0, len(used))]
            slope = jax.grad(loss)(arrays, rows)
            now = loss(arrays, jnp.asarray(away[: CONFIG["aside"]["most"]]))
            better = now < low
            best = jax.tree.map(lambda a, b: jnp.where(better, a, b), arrays, best)
            change, state = tool.update(slope, state)
            return (optax.apply_updates(arrays, change), state, best, jnp.where(better, now, low)), now

        return jax.lax.scan(step, (arrays, state, arrays, jnp.inf), jax.random.split(jax.random.key(seed), steps))

    (_, _, best, _), path = run(arrays, tool.init(arrays))
    return eqx.combine(best, rest), np.asarray(path)


def straight(x, y, seed):
    """The straight line of 14.2 on so many pixels: a fifth of them says how many patterns."""
    order = np.random.default_rng(seed).permutation(len(x))
    away, used = order[: max(len(x) // CONFIG["aside"]["one_in"], 2)], order[max(len(x) // CONFIG["aside"]["one_in"], 2) :]
    fits = {k: linear(k) for k in CONFIG["patterns"] if k < len(used) - 1}
    off = {k: np.mean((f(x[used], y[used], x[away]) - y[away]) ** 2) for k, f in fits.items()}
    return lambda new: fits[min(off, key=off.get)](x[used], y[used], new)


def made_up(model, noise, seed):
    """Simulated pixels: a few measured surfaces mixed, some shade, some water, and the noise of the camera. No real pixel is looked at."""
    c, rng = CONFIG, np.random.default_rng(seed)
    spectra = np.exp(library(model.nm))
    n = c["made"]
    share = rng.dirichlet(np.ones(c["mix"]), n)
    rho = np.einsum("nm,nmb->nb", share, spectra[rng.integers(0, len(spectra), (n, c["mix"]))])
    ln = np.log(rho * rng.uniform(*c["shade"], (n, 1))) + model.sun + model.air(rng.uniform(*c["water"], n))
    ln = ln + noise * rng.normal(size=ln.shape)
    return ln[:, model.know], ln[:, model.feels]


if __name__ == "__main__":
    c = CONFIG
    g, h = load(c["scene"]), load(c["elsewhere"])
    model = Simulator(g)
    noise = np.median(g.noise[g.good][:, model.bands], 0)
    pick = lambda s: (s.ln[s.good][:, model.bands][:, model.know], s.ln[s.good][:, model.bands][:, model.feels])
    x, y = pick(g)
    hidden = g.fold[g.good] == 0
    rng = np.random.default_rng(c["draws"]["test"])
    test = rng.permutation(np.flatnonzero(hidden))[: c["test"]]
    pool = np.flatnonzero(~hidden)
    rms = lambda m: float(np.sqrt(np.mean((np.asarray(eqx.filter_jit(jax.vmap(m))(jnp.asarray(x[test]))) - y[test]) ** 2)))

    long, short = ((c["steps"][k], c["rate"][k]) for k in ("long", "short"))
    sx, sy = made_up(model, noise, c["draws"]["made"])
    fx, fy = pick(h)
    first = {}
    for name, (a, b) in {"simulated": (sx, sy), "another place": (fx, fy)}.items():
        first[name] = train(begin(a, b, 0), a, b, *long, 0)[0]
        print(name, "untouched", rms(first[name]), flush=True)
    untouched = {name: np.asarray(jax.vmap(m)(jnp.asarray(x[test]))) for name, m in first.items()}
    place = np.argwhere(g.good)
    rows = []
    for where, n in [*(("everywhere", n) for n in c["pixels"]), *(("one corner", n) for n in c["corner"])]:
        for seed in c["seeds"]:
            draw = np.random.default_rng(100 * seed + n)
            if where == "everywhere":
                some = draw.permutation(pool)[:n]
            else:  # a pixel and the ones around it
                some = pool[np.argsort(((place[pool] - place[draw.choice(pool)]) ** 2).sum(1))[:n]]
            a, b = x[some], y[some]
            row = dict(where=where, n=n, seed=seed, nothing=rms(train(begin(a, b, seed), a, b, *(long if n >= c["long_from"] else short), seed)[0]))
            row["line"] = float(np.sqrt(np.mean((straight(a, b, seed)(x[test]) - y[test]) ** 2)))
            for name, m in first.items():
                row[name] = rms(train(m, a, b, *short, seed)[0])
            # a mean error a band, and nothing else learned
            for name, m in first.items():
                miss = (b - np.asarray(jax.vmap(m)(jnp.asarray(a)))).mean(0)
                row[f"{name}, shifted"] = float(np.sqrt(np.mean((untouched[name] + miss - y[test]) ** 2)))
            rows.append(row)
        print(rows[-1], flush=True)
    save("pretrain", dict(rows=rows, untouched={k: rms(m) for k, m in first.items()}, noise=float(np.sqrt((g.r[g.good][test] ** 2).mean())), test=len(test)))
