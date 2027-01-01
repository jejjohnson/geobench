"""The network that says what is in a tile, and how it learns."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from fields import HERE, looks
from scipy.special import softmax
from scores import curve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KINDS = CONFIG["kinds"]


class Judge(eqx.Module):
    """Four times half the size and more channels, a mean over the tile, and a score for
    each kind."""

    layers: list
    norms: list
    last: eqx.nn.Linear
    drop: eqx.nn.Dropout

    def __init__(self, bands, kinds, *, key):
        wide = CONFIG["wide"]
        *keys, end = jax.random.split(key, 2 * len(wide) + 1)
        self.layers, self.norms, before = [], [], bands
        for k, w in enumerate(wide):
            self.layers.append(
                [
                    eqx.nn.Conv2d(before, w, 3, 2, 1, key=keys[2 * k]),
                    eqx.nn.Conv2d(w, w, 3, 1, 1, key=keys[2 * k + 1]),
                ]
            )
            self.norms.append([eqx.nn.GroupNorm(CONFIG["groups"], w) for _ in range(2)])
            before = w
        self.last = eqx.nn.Linear(2 * before, kinds, key=end)
        self.drop = eqx.nn.Dropout(CONFIG["drop"])

    def __call__(self, x, key=None):
        """Scores, (kind,), of a tile, (band, row, column)."""
        for (down, same), (a, b) in zip(self.layers, self.norms, strict=True):
            x = jax.nn.gelu(a(down(x)))
            x = x + jax.nn.gelu(b(same(x)))
        x = jnp.concatenate([x.mean((1, 2)), x.max((1, 2))])
        return self.last(self.drop(x, key=key, inference=key is None))


def tiles():
    """The tiles as a network sees them, their kinds as numbers, and their scenes."""
    with np.load(HERE / "tiles.npz") as file:
        seen = np.stack([looks(one) for one in file["light"]])
        kind = np.array([KINDS.index(k) for k in file["kind"]])
        return seen, kind, file["scene"], file["place"]


def teach(
    seen, kind, seed, bands=(0, 1, 2, 3, 4, 5), rare=0.5, kinds=None, passes=None
):
    """Train on tiles. A kind weighs (the mean count / its count) to the power `rare`.
    Without `kinds` there are as many as `KINDS` has."""
    c, n = CONFIG, len(kind)
    bands, passes = list(bands), passes or c["passes"]
    kinds = kinds or len(KINDS)
    count = np.bincount(kind, minlength=kinds)
    weight = (count.mean() / np.maximum(count, 1)) ** rare
    weight = jnp.array(weight, "float32")
    rng = np.random.default_rng(seed)
    judge = Judge(len(bands), kinds, key=jax.random.key(seed))
    judge = jax.tree.map(
        lambda a: a.astype("float32") if eqx.is_inexact_array(a) else a, judge
    )
    steps = passes * (n // c["batch"])
    rate = optax.warmup_cosine_decay_schedule(
        0, c["rate"], int(c["warm"] * steps), steps
    )
    tool = optax.adamw(rate, weight_decay=c["decay"])
    state = tool.init(eqx.filter(judge, eqx.is_inexact_array))

    def loss(judge, x, k, keys):
        ln = jax.nn.log_softmax(jax.vmap(judge)(x, keys))
        each = -jnp.take_along_axis(ln, k[:, None], 1)[:, 0]
        return (weight[k] * each).sum() / weight[k].sum()

    @eqx.filter_jit
    def step(judge, state, x, k, key):
        value, slope = eqx.filter_value_and_grad(loss)(
            judge, x, k, jax.random.split(key, len(k))
        )
        change, state = tool.update(slope, state, eqx.filter(judge, eqx.is_array))
        return eqx.apply_updates(judge, change), state, value

    key = jax.random.key(seed + 1)
    for _ in range(passes):
        order = rng.permutation(n)
        for k in range(n // c["batch"]):
            at = np.sort(order[k * c["batch"] : (k + 1) * c["batch"]])
            x = seen[at][:, bands]
            gain = rng.normal(0, c["gain"], (len(at), 1, 1, 1)) + rng.normal(
                0, c["gain"] / 3, (len(at), len(bands), 1, 1)
            )
            x = (x + gain).astype("float32")
            turn = rng.integers(0, 2, 3)
            x = x[:, :, :: 1 - 2 * turn[0], :: 1 - 2 * turn[1]]
            x = x.transpose(0, 1, 3, 2) if turn[2] else x
            key, one = jax.random.split(key)
            judge, state, _ = step(judge, state, np.ascontiguousarray(x), kind[at], one)
    return judge


@eqx.filter_jit
def _scores(judge, x):
    return jax.lax.map(judge, x, batch_size=64)


def chances(judge, seen, bands=(0, 1, 2, 3, 4, 5)):
    """The chance of each kind, (tile, kind)."""
    return softmax(np.asarray(_scores(judge, seen[:, list(bands)])).astype(float), 1)


def averaged(chance, truth):
    """The average precision of each kind: the mean, over its tiles, of the share of
    right ones among all tiles with at least that chance."""
    out = []
    for k in range(chance.shape[1]):
        right = (truth == k)[np.argsort(-chance[:, k], kind="stable")]
        out.append(curve(right, right.sum())[2] if right.any() else None)
    return out
