"""The network of 20.5: from a picture and the wind that we were told to a posterior, and
the made-up pictures that it learns from."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from balance import MADE, Ground
from geonnax.mixture import MixtureOfGaussiansDenseHead
from inversion import BIN, HERE, HOUR, SIZE, cells, chain, reader_of, real
from winds import CONFIG as WINDS

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


class Posterior(eqx.Module):
    """q(y | picture, told wind), a few bell curves over y = (ln(Q / U) with Q / U in
    kg/m, ln(U / told)). Both leave ln Q as a sum, with its own bars."""

    layers: tuple
    body: eqx.nn.Linear
    head: MixtureOfGaussiansDenseHead

    @classmethod
    def begin(cls, seed):
        c = CONFIG
        keys = jax.random.split(jax.random.key(seed), len(c["channels"]) + 2)
        layers, shape, before = [], np.array(MADE["cells"]) // BIN, 1
        for key, after in zip(keys, c["channels"], strict=False):
            layers.append(eqx.nn.Conv2d(before, after, 3, 2, 1, key=key))
            shape, before = (shape + 1) // 2, after
        size = before * int(shape.prod()) + 1
        net = cls(
            tuple(layers),
            eqx.nn.Linear(size, c["features"], key=keys[-2]),
            MixtureOfGaussiansDenseHead.init(
                c["features"], c["parts"], 2, key=keys[-1]
            ),
        )
        single = lambda a: a.astype("float32") if eqx.is_inexact_array(a) else a
        return jax.tree.map(single, net)

    def __call__(self, picture, told):
        """The shares, the middles and the ln of the widths of the bell curves."""
        x = jnp.arcsinh(picture / CONFIG["calm"])[None]
        for layer in self.layers:
            x = jax.nn.gelu(layer(x))
        x = jax.nn.gelu(self.body(jnp.append(x.ravel(), jnp.log(told / 3))))
        return self.head(x)


def unlikely(net, picture, told, y):
    """-ln q(y | picture, told): what training makes small."""
    share, middle, log_width = net(picture, told)
    parts = jax.scipy.stats.norm.logpdf(y, middle, jnp.exp(log_width)).sum(-1)
    return -jax.nn.logsumexp(parts + jnp.log(share))


def even(rng, count):
    """Plumes of 1 kg/s without a clump, from the chain of 20.1, for winds as in the
    ragged ones."""
    rule, z = CONFIG["smooth"], np.zeros((count, SIZE))
    t = np.array(jax.vmap(real)(jnp.array(z)))
    wind = np.exp(rng.uniform(*np.log(MADE["worlds"]["wind"]), count))
    t[:, 0] = -np.log(wind)
    t[:, 1] = rule["turn"] * rng.normal(size=count)
    t[:, 2:4] = rule["place"] * rng.normal(size=(count, 2))
    t[:, 4] = rng.uniform(*np.log(rule["width"]), count)
    t[:, 5] = rng.uniform(*rule["growth"], count)
    gas = jax.lax.map(chain, jnp.array(t), batch_size=64)
    return np.array(gas, "float32"), wind


class Examples:
    """Pictures with a known leak, made while the network learns."""

    def __init__(self, kind):
        ground = Ground()
        reader = reader_of(ground)
        self.unit, self.gas, self.reads = ground.unit, reader.gas, reader.reads
        rng = np.random.default_rng(CONFIG["ground"]["seed"])
        pieces = range(CONFIG["ground"]["pieces"])
        self.ground = np.array(
            [cells(ground.piece(rng, MADE["cells"])) for _ in pieces], "float32"
        )
        with np.load(HERE / "fits/training.npz") as f:
            self.plumes, self.wind = f["gas"], f["worlds"][:, 0]
        if kind == "even":
            self.plumes, self.wind = even(rng, len(self.plumes))

    def draw(self, rng):
        """A batch: pictures, told winds, and the y that is true."""
        n = CONFIG["batch"]
        k = rng.integers(len(self.plumes), size=n)
        rate = np.exp(rng.uniform(*np.log(CONFIG["rates"]), n)) / HOUR
        gas = self.plumes[k] * rate[:, None, None] / self.unit
        picture = np.interp(gas, self.gas, self.reads)
        picture += self.ground[rng.integers(len(self.ground), size=n)]
        over = rng.random(n) < 0.5  # a plume and its mirror image are as likely
        picture[over] = picture[over, ::-1]
        error = WINDS["error"] * rng.normal(size=n)
        told = self.wind[k] * np.exp(error)
        y = np.stack([np.log(rate / self.wind[k]), -error], 1)
        return tuple(v.astype("float32") for v in (picture, told, y))


def train(kind, seed):
    """A network after its training, and how unlikely the truth was at each step."""
    c, net = CONFIG, Posterior.begin(seed)
    examples, rng = Examples(kind), np.random.default_rng(seed)
    arrays, rest = eqx.partition(net, eqx.is_inexact_array)
    rate = optax.warmup_cosine_decay_schedule(0, c["rate"], c["warm"], c["steps"])
    tool = optax.chain(
        optax.clip_by_global_norm(c["steepest"]),
        optax.adamw(rate, weight_decay=c["decay"]),
    )

    def loss(arrays, *batch):
        net = eqx.combine(arrays, rest)
        return jax.vmap(unlikely, (None, 0, 0, 0))(net, *batch).mean()

    @jax.jit
    def step(arrays, state, *batch):
        value, slope = jax.value_and_grad(loss)(arrays, *batch)
        change, state = tool.update(slope, state, arrays)
        return optax.apply_updates(arrays, change), state, value

    state, path = tool.init(arrays), []
    for _ in range(c["steps"]):
        arrays, state, value = step(arrays, state, *examples.draw(rng))
        path.append(value)
    return eqx.combine(arrays, rest), np.asarray(path)


def restore(name):
    """A network that `fit_networks.py` trained."""
    return eqx.tree_deserialise_leaves(HERE / f"nets/{name}.eqx", Posterior.begin(0))
