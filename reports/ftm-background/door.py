"""A narrow door for spectra: a network that has to say a pixel in a few numbers, and to draw it again from them."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from ground import patterns

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


class Door(eqx.Module):
    """Patterns with a small network beside them, in and out. Without the networks it is the pattern method."""

    mean: jax.Array
    p: jax.Array  # (bands, code)
    size: jax.Array  # of each pattern
    scale: jax.Array  # of each band: its noise
    squeeze: eqx.nn.MLP
    draw: eqx.nn.MLP

    def encode(self, y):
        z = (y - self.mean) @ self.p / self.size
        return z + self.squeeze(z)

    def decode(self, z):
        return self.mean + (self.p * self.size) @ z + self.scale * self.draw(z)

    def __call__(self, y):
        return self.decode(self.encode(y))


def last_is_zero(net):
    """The same network, but it says nothing before it has learned."""
    return eqx.tree_at(lambda n: (n.layers[-1].weight, n.layers[-1].bias), net, replace_fn=jnp.zeros_like)


def train(y, noise, code, steps, seed):
    """Learn a door from pixels (pixels, bands). Returns it with the loss, in noises squared."""
    mean, p, size = patterns(y, code)
    a, b = jax.random.split(jax.random.key(seed))
    net = lambda out, key: last_is_zero(eqx.nn.MLP(code, out, CONFIG["width"], CONFIG["depth"], jnp.tanh, key=key))
    door = Door(jnp.asarray(mean), jnp.asarray(p), jnp.asarray(np.sqrt(size)), jnp.asarray(np.median(noise, 0)), net(code, a), net(y.shape[1], b))
    fixed = lambda d: (d.mean, d.p, d.size, d.scale)
    learns = eqx.tree_at(fixed, jax.tree.map(eqx.is_inexact_array, door), (False,) * 4)
    arrays, rest = eqx.partition(door, learns)
    data, weight = jnp.asarray(y), 1 / jnp.asarray(noise)
    tool = optax.chain(optax.clip_by_global_norm(CONFIG["steepest"]), optax.adam(optax.cosine_decay_schedule(CONFIG["rate"], steps)))

    def loss(arrays, rows):
        door = eqx.combine(arrays, rest)
        return jnp.mean(jnp.minimum(((jax.vmap(door)(data[rows]) - data[rows]) * weight[rows]) ** 2, CONFIG["wildest"] ** 2))

    @jax.jit
    def run(arrays, state):
        def step(carry, key):
            arrays, state = carry
            value, slope = jax.value_and_grad(loss)(arrays, jax.random.randint(key, (CONFIG["batch"],), 0, len(data)))
            change, state = tool.update(slope, state)
            return (optax.apply_updates(arrays, change), state), value

        return jax.lax.scan(step, (arrays, state), jax.random.split(jax.random.key(seed + 1), steps))

    (arrays, _), losses = run(arrays, tool.init(arrays))
    return eqx.combine(arrays, rest), np.asarray(losses)


@eqx.filter_jit
def _each(door, y):
    return jax.vmap(door)(y)


def redraw(door, y):
    """Every pixel through the door and back, (pixels, bands)."""
    return np.asarray(_each(door, jnp.asarray(y)))
