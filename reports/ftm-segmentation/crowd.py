"""A network that gives each plume a mask of its own: for every pixel whether it is
plume, and a step towards its source."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from worlds import HERE  # first: it sets the path to chapter 16
from geonnax.unet import UNet
from geoops.segment import Watershed
from grounds import look
from net import CONFIG as NET
from net import wrong
from puffs import ragged
from scipy.ndimage import center_of_mass, gaussian_filter, label, map_coordinates
from scipy.special import expit
from skimage.morphology import h_maxima

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


class Crowd(eqx.Module):
    """A U-Net from the three maps of chapter 16 to three others: a logit for plume, and a
    step towards the source, down and right, in units of `step` pixels."""

    net: UNet

    @classmethod
    def begin(cls, seed):
        n = NET
        net = UNet.init(
            n["dim"],
            key=jax.random.key(seed),
            channels=3,
            out_channels=3,
            dim_mults=tuple(n["levels"]),
            groups=n["groups"],
            attn_heads=n["heads"],
            attn_dim_head=n["dim"],
            squeeze_excite=False,
            weight_standardize=False,  # as in chapter 16
            consolidate_upsample_fmaps=False,
        )
        single = lambda a: a.astype("float32") if eqx.is_inexact_array(a) else a
        return cls(jax.tree.map(single, net))

    def __call__(self, pictures):
        n = NET
        return self.net(
            jnp.stack(
                [
                    jnp.clip(pictures[0], -n["loud"], n["loud"]) / n["calm"],
                    jnp.clip(pictures[1], *n["strange"]),
                    jnp.clip(pictures[2], -n["bright"], n["bright"]),
                ]
            )
        )


def pad(rng, unit, size, wind, reach):
    """The leaks of one pad: one shape, since they share the wind, moved and with rates
    of their own. Yields the gas on a box and how far its middle is from the pad's."""
    c = CONFIG
    shape = ragged(rng, unit, size, wind, reach)
    at = np.zeros(2, int)
    for _ in range(rng.integers(c["many"][0], c["many"][1] + 1)):
        yield np.exp(rng.uniform(*np.log(c["rates"]))) * shape, at.copy()
        way, far = rng.uniform(0, 2 * np.pi), np.exp(rng.uniform(*np.log(c["apart"])))
        at = at + np.round(far * np.array([np.sin(way), np.cos(way)])).astype(int)


def owners(leaks, shape, noise):
    """Whose pixel it is: the leak with the most gas there, if all leaks together
    have enough to belong to a plume, and 0 elsewhere."""
    best, name, total = np.zeros(shape), np.zeros(shape, int), np.zeros(shape)
    for k, (place, gas) in enumerate(leaks, 1):
        total[place] += gas
        more = gas > best[place]
        best[place] = np.where(more, gas, best[place])
        name[place] = np.where(more, k, name[place])
    return np.where(total > NET["leaks"]["seen"] * noise, name, 0), total


def targets(name, sources):
    """The three maps that the network should give. A step is `step` pixels long, and
    shorter only where the source is nearer than that."""
    rows, columns = np.indices(name.shape)
    at = np.vstack([[0, 0], sources]) if len(sources) else np.zeros((1, 2))
    way = np.stack([at[name, 0] - rows, at[name, 1] - columns])
    way = way / np.maximum(np.hypot(*way), CONFIG["step"])
    return np.stack([name > 0, *np.where(name > 0, way, 0)]).astype("float32")


def crowded(ground, rng):
    """A copy of a scene with pads in it: its pictures and the three maps."""
    c, half = CONFIG, NET["leaks"]["reach"] // 2
    wide, leaks, sources = [n + 2 * half for n in ground.shape], [], []
    total = np.zeros(wide)
    for _ in range(c["groups"]):
        wind = np.exp(rng.uniform(*np.log(NET["leaks"]["wind"])))
        base = np.array([rng.integers(0, n) for n in ground.shape])
        for gas, move in pad(rng, ground.unit, ground.size, wind, 2 * half):
            r, k = base + move
            if not (0 <= r < ground.shape[0] and 0 <= k < ground.shape[1]):
                continue
            place = slice(r, r + 2 * half), slice(k, k + 2 * half)
            leaks.append((place, gas))
            sources.append((r - 0.5, k - 0.5))
            total[place] += gas
    inside = slice(half, -half), slice(half, -half)
    pictures, noise = look(ground.ln + ground.darker(total[inside]), ground)
    name, _ = owners(leaks, wide, noise)
    name = np.where(ground.sees, name[inside], 0)
    seen = [s if (name == k).sum() else (-99, -99) for k, s in enumerate(sources, 1)]
    return pictures, targets(name, np.array(seen, float))


def tile(rng, scene):
    """A random piece, turned over at random; the ways turn with it."""
    side, (pictures, maps) = NET["tile"], scene
    r, c = (rng.integers(0, n - side + 1) for n in maps.shape[1:])
    box = slice(r, r + side), slice(c, c + side)
    a, b = rng.choice([-1, 1], 2)
    turn = slice(None, None, a), slice(None, None, b)
    maps = maps[:, *box][:, *turn] * np.array([1, a, b], "float32")[:, None, None]
    return pictures[:, *box][:, *turn], maps


def loss(net, x, t):
    """The loss of chapter 16 for the mask, and the error of the step where there is
    plume."""
    out, on = jax.vmap(net)(x), t[:, 0]
    step = jnp.abs(out[:, 1:] - t[:, 1:]).sum(1)
    return wrong(out[:, 0], on) + CONFIG["weight"] * (step * on).sum() / (on.sum() + 1)


def train(net, made, seed):
    n = NET
    rng = np.random.default_rng(seed)
    arrays, rest = eqx.partition(net, eqx.is_inexact_array)
    rate = optax.warmup_cosine_decay_schedule(0, n["rate"], n["warm"], n["steps"])
    tool = optax.chain(optax.clip_by_global_norm(n["steepest"]), optax.adam(rate))

    @jax.jit
    def step(arrays, state, x, t):
        value, slope = jax.value_and_grad(lambda a: loss(eqx.combine(a, rest), x, t))(arrays)
        change, state = tool.update(slope, state)
        return optax.apply_updates(arrays, change), state, value

    state, path = tool.init(arrays), []
    for _ in range(n["steps"]):
        x, t = zip(*(tile(rng, made[rng.integers(len(made))]) for _ in range(n["batch"])), strict=True)
        arrays, state, value = step(arrays, state, np.stack(x), np.stack(t))
        path.append(float(value))
    return eqx.combine(arrays, rest), np.array(path)


@eqx.filter_jit
def _tiles(net, x):
    return jax.lax.map(net, x, batch_size=16)


def read(net, pictures):
    """The three maps of a whole scene, from tiles that overlap, as chapter 16 reads."""
    side, over = NET["tile"], NET["tile"] // 4
    step, shape = side - over, pictures.shape[1:]
    more = [(over, over + (side - 2 * over - n) % step) for n in shape]
    x = np.pad(pictures, [(0, 0), *more], mode="reflect")
    corners = [(r, c) for r in range(0, x.shape[1] - side + 1, step) for c in range(0, x.shape[2] - side + 1, step)]
    hill = np.sin(np.pi * (np.arange(side) + 0.5) / side) ** 2
    hill = np.outer(hill, hill)
    total, weight = np.zeros((3, *x.shape[1:])), np.zeros(x.shape[1:])
    cut = np.stack([x[:, r : r + side, c : c + side] for r, c in corners])
    for (r, c), one in zip(corners, np.asarray(_tiles(net, cut)), strict=True):
        total[:, r : r + side, c : c + side] += hill * one
        weight[r : r + side, c : c + side] += hill
    return (total / weight)[:, over : over + shape[0], over : over + shape[1]]


def follow(maps, mask, borrow):
    """Where the pixels of a mask end when they follow the steps: their rows and columns,
    (2, pixels). The steps are means over `borrow` pixels, so those next to the mask are
    borrowed from it."""
    c, sure = CONFIG, expit(maps[0])
    weight = gaussian_filter(sure, borrow) + 1e-6
    steps = [c["step"] * gaussian_filter(m * sure, borrow) / weight for m in maps[1:]]
    at, last = np.array(np.nonzero(mask), float), np.array(mask.shape)[:, None] - 1
    for _ in range(c["steps"]):
        at += [c["part"] * map_coordinates(s, at, order=1, mode="nearest") for s in steps]
        at = np.clip(at, 0, last)
    return at


def plumes(maps, clean, line, pull, borrow, end=None):
    """A number for each clean pixel above `line`, the same for those that end in the same
    place. An end is a peak in the number of pixels that arrive, if it stands out by
    `pull` of them. Pixels that end nowhere near one join the part that they touch, and a
    piece in which nothing ends stays one part. `end` are the places if nobody walks."""
    c, mask = CONFIG, (maps[0] > line) & clean
    alone = label(mask, np.ones((3, 3)))[0]
    if not mask.any():
        return alone, np.zeros((0, 2)), np.zeros((2, 0))
    end = follow(maps, mask, borrow) if end is None else end
    came, place = np.zeros(mask.shape), np.round(end).astype(int)
    np.add.at(came, (place[0], place[1]), 1.0)
    came = gaussian_filter(came, c["blur"]) * 2 * np.pi * c["blur"] ** 2
    tops, many = label(h_maxima(came, pull), np.ones((3, 3)))
    if not many:
        return alone, np.zeros((0, 2)), end
    sources = np.array(center_of_mass(tops > 0, tops, range(1, many + 1)))
    far = np.sqrt(((end.T[:, None] - sources[None]) ** 2).sum(-1))
    part = np.zeros(mask.shape, int)
    part[mask] = np.where(far.min(1) < c["reach"], far.argmin(1) + 1, 0)
    part = Watershed(connectivity=8)(np.zeros(mask.shape), part.astype("int32"), mask)
    return np.where(mask & (part == 0), alone + many, part), sources, end


def store(name, net):
    (HERE / "nets").mkdir(exist_ok=True)
    eqx.tree_serialise_leaves(HERE / f"nets/{name}.eqx", net)


def restore(name):
    return eqx.tree_deserialise_leaves(HERE / f"nets/{name}.eqx", Crowd.begin(0))
