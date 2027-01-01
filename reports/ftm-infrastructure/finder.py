"""The network that finds pads: what it learns from, how it learns, and how it reads a
field. One U-Net gives six maps: hills on the middle of each pad, the height and the
width of its box, the pad itself, and tanks in each pixel."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import shapely
from fields import HERE
from geonnax.backbones import UNet
from scipy.ndimage import maximum_filter
from scipy.special import logit
from scores import shared

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HILL, HIGH, WIDE, PAD, TANKS = range(5)
BANDS = (0, 1, 2, 3, 4, 5, 6, 7)  # six of Sentinel-2 and two of Sentinel-1


class Finder(eqx.Module):
    """A U-Net from six bands to five maps.

    Attributes:
        net: The U-Net.
        uses: Which of the bands it gets.
    """

    net: UNet
    uses: tuple = eqx.field(static=True)

    @classmethod
    def begin(cls, seed, uses=BANDS[:6]):
        c = CONFIG
        net = UNet.init(
            c["dim"],
            key=jax.random.key(seed),
            channels=len(uses),
            out_channels=5,
            dim_mults=tuple(c["levels"]),
            groups=c["groups"],
            attn_heads=c["heads"],
            attn_dim_head=c["dim"],
            # both would mix the far ends of a tile, whose size isn't the field's
            squeeze_excite=False,
            consolidate_upsample_fmaps=False,
        )
        single = lambda a: a.astype("float32") if eqx.is_inexact_array(a) else a
        return cls(jax.tree.map(single, net), tuple(uses))

    def __call__(self, seen):
        """Five maps: two logits, two logarithms of pixels, one of tanks a pixel."""
        rare, few = logit(CONFIG["rare"]), np.log(CONFIG["few"])
        side = CONFIG["side"]
        start = jnp.array([rare, side, side, rare, few], "float32")[:, None, None]
        return self.net(seen[jnp.array(self.uses)]) + start


def answers(field, pads=None, tanks=None):
    """What the network should say about a field, and where it may say anything.

    Returns:
        Five maps (hills, ln of a box's height and width where its middle is, the pad,
        tanks) and a map of weights, which is zero on outlines too small for a pad.
    """
    pads = field.pads if pads is None else pads
    tanks = field.tanks if tanks is None else tanks
    side, width = field.side, CONFIG["hill"]
    out = np.zeros((5, side, side), "float32")
    reach = int(np.ceil(4 * width))
    step = np.arange(-reach, reach + 1)
    for left, top, right, bottom in shapely.bounds(pads):
        row, column = (top + bottom) / 2, (left + right) / 2
        r, c = int(row), int(column)
        if not (0 <= r < side and 0 <= c < side):
            continue
        rows, columns = r + step, c + step
        ok_r, ok_c = (q[(q >= 0) & (q < side)] for q in (rows, columns))
        far = (ok_r[:, None] - r) ** 2 + (ok_c[None] - c) ** 2
        box = np.ix_(ok_r, ok_c)
        out[HILL][box] = np.maximum(out[HILL][box], np.exp(-0.5 * far / width**2))
        out[HIGH, r, c] = np.log(max(bottom - top, 1))
        out[WIDE, r, c] = np.log(max(right - left, 1))
    out[PAD] = field.drawn(pads)
    at = np.floor(tanks).astype(int)
    at = at[((at >= 0) & (at < side)).all(1)]
    np.add.at(out[TANKS], tuple(at.T), 1)
    weight = ~(field.drawn(field.small, touched=True) & (out[PAD] == 0))
    return out, weight.astype("float32")


def wrong(maps, true, weight):
    """What training makes small, for a batch of tiles: four parts."""
    c = CONFIG
    p, peak = jax.nn.sigmoid(maps[:, HILL]), true[:, HILL] == 1
    sure, near = c["focal"]["sure"], c["focal"]["near"]
    ln = lambda z: jax.nn.log_sigmoid(z)
    hit = (1 - p) ** sure * ln(maps[:, HILL])
    miss = (1 - true[:, HILL]) ** near * p**sure * ln(-maps[:, HILL])
    pads = jnp.maximum(peak.sum(), 1)
    hills = -jnp.where(peak, hit, miss * weight).sum() / pads
    size = jnp.abs(maps[:, [HIGH, WIDE]] - true[:, [HIGH, WIDE]])
    box = (size * peak[:, None]).sum() / pads
    q, m = jax.nn.sigmoid(maps[:, PAD]) * weight, true[:, PAD]
    dice = 1 - (2 * (q * m).sum() + 1) / (q.sum() + m.sum() + 1)
    entropy = optax.sigmoid_binary_cross_entropy(maps[:, PAD], m)
    pad = (entropy * weight).mean() + dice
    # a Poisson law for the tanks in a pixel
    rate = jnp.clip(maps[:, TANKS], *c["clip"])
    tanks = (jnp.exp(rate) - true[:, TANKS] * rate).mean()
    parts = dict(hills=hills, box=box, pad=pad, tanks=tanks)
    return sum(c["parts"][k] * v for k, v in parts.items()), parts


class Ground:
    """Where tiles may come from: a field's picture, its answers, and its blocks."""

    def __init__(self, field, answer, blocks):
        self.seen, (self.true, self.weight) = field.seen, answer
        self.blocks = np.array(blocks) * CONFIG["block"]

    def tile(self, rng):
        """A random tile, turned over at random, and a bit brighter or darker."""
        side, free = CONFIG["tile"], CONFIG["block"] - CONFIG["tile"]
        r, c = self.blocks[rng.integers(len(self.blocks))] + rng.integers(0, free, 2)
        box = slice(None), slice(r, r + side), slice(c, c + side)
        seen, true, weight = self.seen[box], self.true[box], self.weight[box[1:]]
        gain = rng.normal(0, CONFIG["gain"]) + rng.normal(
            0, CONFIG["gain"] / 3, (len(seen), 1, 1)
        )
        seen = seen + gain.astype("float32")
        if (
            rng.random() < 0.5
        ):  # north and west change places, and so do the box's sides
            seen, weight = seen.transpose(0, 2, 1), weight.T
            true = true[[HILL, WIDE, HIGH, PAD, TANKS]].transpose(0, 2, 1)
        turn = tuple(slice(None, None, k) for k in rng.choice([-1, 1], 2))
        return seen[:, *turn], true[:, *turn], weight[turn]


def every_block(field, without=()):
    """The blocks of a field, by row and column, without some."""
    n = field.side // CONFIG["block"]
    out = {tuple(b) for b in without}
    return [(r, c) for r in range(n) for c in range(n) if (r, c) not in out]


def train(finder, grounds, seed, steps=None):
    """Adam on random tiles, as many from each ground. Returns the network and its loss
    at each step."""
    c = CONFIG
    steps = steps or c["steps"]
    rng = np.random.default_rng(seed)
    arrays, rest = eqx.partition(finder, eqx.is_inexact_array)
    rate = optax.warmup_cosine_decay_schedule(0, c["rate"], c["warm"], steps)
    tool = optax.chain(optax.clip_by_global_norm(c["steepest"]), optax.adam(rate))

    def loss(arrays, *batch):
        return wrong(jax.vmap(eqx.combine(arrays, rest))(batch[0]), *batch[1:])

    @jax.jit
    def step(arrays, state, *batch):
        (value, parts), slope = jax.value_and_grad(loss, has_aux=True)(arrays, *batch)
        change, state = tool.update(slope, state)
        return optax.apply_updates(arrays, change), state, (value, parts)

    state, path = tool.init(arrays), []
    for _ in range(steps):
        tiles = [
            grounds[rng.integers(len(grounds))].tile(rng) for _ in range(c["batch"])
        ]
        batch = (np.stack(part) for part in zip(*tiles, strict=True))
        arrays, state, value = step(arrays, state, *batch)
        path.append(value)
    path = [[float(v), *(float(p) for p in parts.values())] for v, parts in path]
    return eqx.combine(arrays, rest), np.array(path)


@eqx.filter_jit
def _tiles(finder, x):
    return jax.lax.map(finder, x, batch_size=4)


def read(finder, seen):
    """The five maps of a picture, from tiles that overlap: a pixel near the middle of
    a tile counts more, so that no seams show."""
    side, over = 2 * CONFIG["tile"], CONFIG["blank"]
    step, shape = side - over, seen.shape[1:]
    more = [(over, over + (side - 2 * over - n) % step) for n in shape]
    x = np.pad(seen, [(0, 0), *more], mode="reflect")
    corners = [
        (r, c)
        for r in range(0, x.shape[1] - side + 1, step)
        for c in range(0, x.shape[2] - side + 1, step)
    ]
    ramp = np.clip(
        (np.minimum(np.arange(side), np.arange(side)[::-1]) + 0.5) / over, 0, 1
    )
    ramp = np.outer(ramp, ramp).astype("float32")
    total = np.zeros((5, *x.shape[1:]), "float32")
    weight = np.zeros(x.shape[1:], "float32")
    for k in range(0, len(corners), 32):
        some = corners[k : k + 32]
        cut = np.stack([x[:, r : r + side, c : c + side] for r, c in some])
        for (r, c), one in zip(some, np.asarray(_tiles(finder, cut)), strict=True):
            total[:, r : r + side, c : c + side] += ramp * one
            weight[r : r + side, c : c + side] += ramp
    inside = slice(over, over + shape[0]), slice(over, over + shape[1])
    return total[:, *inside] / weight[inside]


def finds(maps):
    """Boxes from the maps: the tops of the hills, each with its height, width and
    score, the strongest first. Of two that overlap much, the stronger one stays.

    Returns:
        Boxes, (find, 4) as top, left, bottom, right, and scores, (find,).
    """
    c = CONFIG
    score = np.asarray(jax.nn.sigmoid(maps[HILL]))
    top = (score == maximum_filter(score, c["peak"])) & (score > c["worth"])
    at = np.argwhere(top)
    at = at[np.argsort(-score[top], kind="stable")][: c["most"]]
    half = np.exp(maps[[HIGH, WIDE]][:, *at.T]).T / 2
    boxes = np.concatenate([at + 0.5 - half, at + 0.5 + half], 1)
    keep = []
    tree = shapely.STRtree(
        shapely.box(boxes[:, 1], boxes[:, 0], boxes[:, 3], boxes[:, 2])
    )
    dropped = np.zeros(len(boxes), bool)
    for k in range(len(boxes)):
        if dropped[k]:
            continue
        keep.append(k)
        near = tree.query(tree.geometries[k])
        near = near[near > k]
        dropped[near[shared(boxes[[k]], boxes[near])[0] > c["overlap"]]] = True
    return boxes[keep], score[tuple(at[keep].T)]


def store(name, finder):
    (HERE / "nets").mkdir(exist_ok=True)
    eqx.tree_serialise_leaves(HERE / f"nets/{name}.eqx", finder)


def restore(name, uses=BANDS[:6]):
    """A network that one of the `fit_` scripts trained."""
    return eqx.tree_deserialise_leaves(HERE / f"nets/{name}.eqx", Finder.begin(0, uses))
