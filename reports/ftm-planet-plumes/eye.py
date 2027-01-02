"""The first eye: a small network that looks at the methane of a tile and says how much
it looks like a plume."""

import equinox as eqx
import jax
import numpy as np
import optax
from orbits import HERE
from scipy.ndimage import convolve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
BELL = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float)


def look(gas):
    """What the network gets for each tile, tile x 2 x row x column: the methane from 0
    (one spread below the tile's mean) to 1 (100 ppb higher), and where there is a
    reading."""
    seen = np.isfinite(gas)
    count = np.maximum(seen.sum((1, 2), keepdims=True), 1)
    x = np.where(seen, gas, 0.0).astype("f8")
    mean = x.sum((1, 2), keepdims=True) / count
    spread = np.sqrt(
        (np.where(seen, x - mean, 0) ** 2).sum((1, 2), keepdims=True) / count
    )
    scaled = np.clip((x - mean + spread) / CONFIG["room"], 0, 1)
    return np.stack([np.where(seen, scaled, 0), seen], 1).astype("f4")


def halve(x):
    """The largest of each 2 x 2 pixels."""
    c, h, w = x.shape
    return x.reshape(c, h // 2, 2, w // 2, 2).max((2, 4))


class Eye(eqx.Module):
    """Two blocks of two convolutions, and two dense layers: a logit for a tile."""

    convolutions: list
    gather: eqx.nn.Linear
    answer: eqx.nn.Linear
    forget: eqx.nn.Dropout

    def __init__(self, key):
        c, keys = CONFIG, jax.random.split(key, 6)
        wide = [2, c["wide"][0], c["wide"][0], c["wide"][1], c["wide"][1]]
        self.convolutions = [
            eqx.nn.Conv2d(a, b, 3, padding=1, key=k)
            for a, b, k in zip(wide[:-1], wide[1:], keys[:4], strict=True)
        ]
        self.gather = eqx.nn.Linear(wide[-1] * 8 * 8, c["dense"], key=keys[4])
        self.answer = eqx.nn.Linear(c["dense"], 1, key=keys[5])
        self.forget = eqx.nn.Dropout(c["forget"])

    def __call__(self, x, key=None):
        for k, layer in enumerate(self.convolutions):
            x = jax.nn.relu(layer(x))
            x = halve(x) if k % 2 else x
        x = jax.nn.relu(self.gather(x.ravel()))
        x = self.forget(x, key=key, inference=key is None)
        return self.answer(x)[0]


def turned(x, rng):
    """A batch turned or flipped in one of the eight ways that keep a square."""
    k = rng.integers(8)
    x = np.rot90(x, k % 4, (2, 3))
    return np.ascontiguousarray(x[..., ::-1] if k > 3 else x)


def train(x, y, seed):
    """Adam on batches with as many plumes as empty tiles."""
    c, rng = CONFIG, np.random.default_rng(seed)
    eye, kinds = Eye(jax.random.key(seed)), [np.flatnonzero(y == k) for k in (1, 0)]
    tool = optax.adam(optax.cosine_decay_schedule(c["rate"], c["steps"]))
    state = tool.init(eqx.filter(eye, eqx.is_array))

    def wrong(eye, x, y, key):
        said = jax.vmap(eye)(x, jax.random.split(key, len(x)))
        return optax.sigmoid_binary_cross_entropy(said, y).mean()

    @eqx.filter_jit
    def step(eye, state, x, y, key):
        slope = eqx.filter_grad(wrong)(eye, x, y, key)
        change, state = tool.update(slope, state)
        return eqx.apply_updates(eye, change), state

    for key in jax.random.split(jax.random.key(seed + 1), c["steps"]):
        k = np.concatenate([rng.choice(a, c["batch"] // 2) for a in kinds])
        batch = turned(x[k], rng), y[k].astype("f4")
        eye, state = step(eye, state, *batch, key)
    return eye


@eqx.filter_jit
def _many(eye, x):
    return jax.vmap(eye)(x)


def ask(eye, x):
    """The logit of each tile."""
    size = CONFIG["at_once"]
    return np.concatenate(
        [np.asarray(_many(eye, x[k : k + size])) for k in range(0, len(x), size)]
    )


def eyes():
    """The trained networks. Their answer to a tile is the mean of their logits."""
    return [
        eqx.tree_deserialise_leaves(HERE / f"nets/eye_{k}.eqx", Eye(jax.random.key(0)))
        for k in range(CONFIG["nets"])
    ]


def blurred(x):
    """The mean of each pixel of a stack of tiles and its neighbours, the middle counted
    most, and how much of that weight lies on readings (of 16)."""
    seen = np.isfinite(x)
    blur = lambda a: convolve(a, BELL[None], mode="constant")
    weight = blur(seen.astype(float))
    return np.where(
        seen, blur(np.where(seen, x, 0)) / np.maximum(weight, 1e-9), np.nan
    ), weight


def heights(gas):
    """The blurred tile over its middle, and nothing where too little of the blur lies on
    readings."""
    soft, weight = blurred(gas - np.nanmedian(gas, (1, 2), keepdims=True))
    return np.where(np.isfinite(soft) & (weight >= CONFIG["company"]), soft, -np.inf)


def loudness(gas):
    """A rule without a network: the loudest spot of the blurred tile over the tile's
    middle, in typical spreads of a pixel."""
    middle = np.nanmedian(gas, (1, 2), keepdims=True)
    spread = 1.4826 * np.nanmedian(np.abs(gas - middle), (1, 2))
    return heights(gas).max((1, 2)) / np.maximum(spread, CONFIG["calm"])
