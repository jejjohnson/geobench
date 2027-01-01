"""A Gaussian process from the free bands to the bands that feel methane, on top of a straight line. All bands share one kernel; how much of each is ground and how much is noise is learned."""

import equinox as eqx
import gaussx
import jax
import jax.numpy as jnp
import kernellib
import lineax as lx
import numpy as np
import optax


class Process(eqx.Module):
    """The settings, before they are made positive."""

    reach: jax.Array  # ln of the length scale of each feature
    ground: jax.Array  # ln variance that the features explain, per output
    flat: jax.Array  # ln variance that is the same everywhere, per output
    light: jax.Array  # ln variance that goes with the noise of the light, per output

    def kernel(self):
        return kernellib.RBF(jnp.exp(self.reach), 1.0)

    def noise(self, j, h):
        return jnp.exp(self.flat[j]) + jnp.exp(self.light[j]) * h


def psd(matrix):
    return lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)


def learn(x, y, h, steps, rate, begin):
    """The settings with the highest marginal likelihood. x (n, features), y (n, outputs), h (n,) the noise variance of the light over its middle, `begin` the first length scale and variance."""
    x, y, h = map(jnp.asarray, (x, y, h))
    n = y.shape[1]
    start = Process(jnp.full(x.shape[1], jnp.log(begin["reach"])), *(jnp.full(n, jnp.log(begin["variance"])) for _ in range(3)))
    tool = optax.adam(rate)

    def loss(p):
        k = p.kernel()(x, x)
        one = lambda j: gaussx.log_marginal_likelihood(jnp.zeros(len(x)), psd(jnp.exp(p.ground[j]) * k + jnp.diag(p.noise(j, h))), y[:, j])
        return -jax.vmap(one)(jnp.arange(n)).sum() / y.size

    @jax.jit
    def run(p, state):
        def step(carry, _):
            p, state = carry
            value, slope = jax.value_and_grad(loss)(p)
            change, state = tool.update(slope, state)
            return (optax.apply_updates(p, change), state), value

        return jax.lax.scan(step, (p, state), None, steps)

    (p, _), values = run(start, tool.init(start))
    return p, np.asarray(values)


def predict(p, x, y, h, new, h_new, part=4000):
    """The mean and the variance of new readings, noise and all, (pixels, outputs)."""
    x, y, h, new = map(jnp.asarray, (x, y, h, new))
    k = p.kernel()(x, x)

    @jax.jit
    def one(j, some):
        cache = gaussx.build_prediction_cache(psd(jnp.exp(p.ground[j]) * k + jnp.diag(p.noise(j, h))), y[:, j])
        cross = jnp.exp(p.ground[j]) * p.kernel()(some, x)
        return gaussx.predict_mean(cache, cross), gaussx.predict_variance(cache, cross, jnp.full(len(some), jnp.exp(p.ground[j])))

    mean, var = [], []
    for j in range(y.shape[1]):
        parts = [one(j, new[i : i + part]) for i in range(0, len(new), part)]
        mean.append(np.concatenate([np.asarray(m) for m, _ in parts]))
        var.append(np.concatenate([np.asarray(v) for _, v in parts]) + np.asarray(p.noise(j, jnp.asarray(h_new))))
    return np.stack(mean, -1), np.stack(var, -1)
