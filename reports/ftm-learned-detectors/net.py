"""The network, what it learns from, and how it reads a whole scene."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from geonnax.unet import UNet
from grounds import HERE, look
from hunt import plume
from puffs import ragged

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


class Detector(eqx.Module):
    """A U-Net from the pictures of `look` to a logit for each pixel."""

    net: UNet
    uses: tuple = eqx.field(static=True)  # which of the pictures it gets

    @classmethod
    def begin(cls, seed, uses=(0, 1, 2)):
        c = CONFIG
        net = UNet.init(
            c["dim"],
            key=jax.random.key(seed),
            channels=len(uses),
            out_channels=1,
            dim_mults=tuple(c["levels"]),
            groups=c["groups"],
            attn_heads=c["heads"],
            attn_dim_head=c["dim"],
            # both would mix the far ends of a tile, whose size isn't the scene's
            squeeze_excite=False,
            # geonnax 0.0.10 gives standardised weights a spread of one, and what
            # comes out of an untrained network is then 1e9
            weight_standardize=False,
            consolidate_upsample_fmaps=False,
        )
        single = lambda a: a.astype("float32") if eqx.is_inexact_array(a) else a
        return cls(jax.tree.map(single, net), tuple(uses))

    def __call__(self, pictures):
        loud, strange = CONFIG["loud"], CONFIG["strange"]
        seen = jnp.stack(
            [
                jnp.clip(pictures[0], -loud, loud) / CONFIG["calm"],
                jnp.clip(pictures[1], *strange),
                jnp.clip(pictures[2], -CONFIG["bright"], CONFIG["bright"]),
            ]
        )
        return self.net(seen[jnp.array(self.uses)])[0]


def white(ground, rng):
    """ln(light) of a made-up scene: pixels from a bell curve with the mean and the
    covariance of the real ones, and no pattern on the ground."""
    pixels = ground.ln[ground.clean]
    root = np.linalg.cholesky(np.cov(pixels.T))
    return pixels.mean(0) + rng.normal(size=ground.ln.shape) @ root.T


def implanted(
    ground, rng, shape="ragged", seen=None, forget=0.0, noise_only=False, each=None
):
    """A copy of a scene with `each` leaks in it: its pictures and the mask, in which a
    share `forget` of the leaks is missing."""
    c, half = CONFIG["leaks"], CONFIG["leaks"]["reach"] // 2
    gas = np.zeros((2, *(n + 2 * half for n in ground.shape)))  # all, and the labelled
    for _ in range(each or c["each"]):
        rate, wind = (np.exp(rng.uniform(*np.log(c[k]))) for k in ("rates", "wind"))
        if shape == "smooth":  # the one of chapters 12 and 13, in four directions
            one = np.zeros((2 * half, 2 * half))
            one[half - 10 : half + 11, half:] = plume(ground, wind, half, 21)
            one = np.rot90(one, rng.integers(4))
        else:
            one = ragged(rng, ground.unit, ground.size, wind, 2 * half)
        r, k = (rng.integers(0, n) for n in ground.shape)
        told = np.array([1.0, rng.random() >= forget])[:, None, None]
        gas[:, r : r + 2 * half, k : k + 2 * half] += told * rate * one
    gas, labelled = gas[:, half:-half, half:-half]
    ln = white(ground, rng) if noise_only else ground.ln
    pictures, noise = look(ln + ground.darker(gas), ground)
    return pictures, (labelled > (seen or c["seen"]) * noise) & ground.sees


def tile(rng, scene, near=0.0):
    """A random tile of a scene, turned over at random. A share `near` of them has a
    pixel of a plume in the middle, or as close to it as the edge allows."""
    side, (pictures, mask) = CONFIG["tile"], scene
    if rng.random() < near:
        at = rng.choice(np.argwhere(mask)) - side // 2
        r, c = (np.clip(a, 0, n - side) for a, n in zip(at, mask.shape, strict=True))
    else:
        r, c = (rng.integers(0, n - side + 1) for n in mask.shape)
    box = slice(r, r + side), slice(c, c + side)
    turn = tuple(slice(None, None, k) for k in rng.choice([-1, 1], 2))
    return pictures[:, *box][:, *turn], mask[box][turn]


def tiles(rng, made, real=(), share=0.0):
    """A batch of tiles, a share of them from real scenes with published masks."""
    out = []
    for _ in range(CONFIG["batch"]):
        if rng.random() < share:
            out.append(tile(rng, real[rng.integers(len(real))], CONFIG["near"]))
        else:
            out.append(tile(rng, made[rng.integers(len(made))]))
    x, m = zip(*out, strict=True)
    return np.stack(x), np.stack(m).astype("float32")


def wrong(logits, mask):
    """What training makes small: cross-entropy, and one less the overlap (Dice)."""
    p = jax.nn.sigmoid(logits)
    dice = 1 - (2 * (p * mask).sum() + 1) / (p.sum() + mask.sum() + 1)
    entropy = optax.sigmoid_binary_cross_entropy(logits, mask).mean()
    return entropy + CONFIG["dice"] * dice


def train(detector, draw, seed):
    """Adam on tiles from `draw(rng)`. Returns the detector and its loss at each step."""
    c, steps = CONFIG, CONFIG["steps"]
    rng = np.random.default_rng(seed)
    arrays, rest = eqx.partition(detector, eqx.is_inexact_array)
    rate = optax.warmup_cosine_decay_schedule(0, c["rate"], c["warm"], steps)
    tool = optax.chain(optax.clip_by_global_norm(c["steepest"]), optax.adam(rate))

    def loss(arrays, x, m):
        return wrong(jax.vmap(eqx.combine(arrays, rest))(x), m)

    @jax.jit
    def step(arrays, state, x, m):
        value, slope = jax.value_and_grad(loss)(arrays, x, m)
        change, state = tool.update(slope, state)
        return optax.apply_updates(arrays, change), state, value

    state, path = tool.init(arrays), []
    for _ in range(steps):
        arrays, state, value = step(arrays, state, *draw(rng))
        path.append(value)
    return eqx.combine(arrays, rest), np.asarray(path)


@eqx.filter_jit
def _tiles(detector, x):
    return jax.lax.map(detector, x, batch_size=16)


def read(detector, pictures):
    """The logit of every pixel of a scene, from tiles that overlap by a quarter: a
    pixel near the middle of a tile counts more, so that no seams show."""
    side, over = CONFIG["tile"], CONFIG["tile"] // 4
    step, shape = side - over, pictures.shape[1:]
    more = [(over, over + (side - 2 * over - n) % step) for n in shape]
    x = np.pad(pictures, [(0, 0), *more], mode="reflect")
    corners = [
        (r, c)
        for r in range(0, x.shape[1] - side + 1, step)
        for c in range(0, x.shape[2] - side + 1, step)
    ]
    cut = np.stack([x[:, r : r + side, c : c + side] for r, c in corners])
    hill = np.sin(np.pi * (np.arange(side) + 0.5) / side) ** 2
    hill = np.outer(hill, hill)
    total, weight = np.zeros((2, *x.shape[1:]))
    for (r, c), one in zip(corners, np.asarray(_tiles(detector, cut)), strict=True):
        total[r : r + side, c : c + side] += hill * one
        weight[r : r + side, c : c + side] += hill
    inside = slice(over, over + shape[0]), slice(over, over + shape[1])
    return total[inside] / weight[inside]


def store(name, detector):
    (HERE / "nets").mkdir(exist_ok=True)
    eqx.tree_serialise_leaves(HERE / f"nets/{name}.eqx", detector)


def restore(name, uses=(0, 1, 2)):
    """A detector that `fit_nets.py` trained."""
    return eqx.tree_deserialise_leaves(
        HERE / f"nets/{name}.eqx", Detector.begin(0, uses)
    )
