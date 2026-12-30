"""The flows of tutorials 14.5 and 14.6, and how they are trained: on some years, stopped by others."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import paramax
from flowjax.bijections import RationalQuadraticSpline
from flowjax.distributions import Normal
from flowjax.flows import coupling_flow


def pair_flow(key, settings, conditions=None):
    """A flow for two values: layers that move one of them by a spline whose shape the other, and the condition, decide."""
    return coupling_flow(
        key,
        base_dist=Normal(jnp.zeros(2)),
        transformer=RationalQuadraticSpline(
            knots=settings["knots"], interval=settings["interval"]
        ),
        cond_dim=conditions,
        flow_layers=settings["layers"],
        nn_width=settings["width"],
    )


def density(flow, z, condition=None):
    """The flow's log density at each row."""
    return paramax.unwrap(flow).log_prob(z, condition)


def train(flow, data, weight, settings, key=None):
    """Adam on the weighted log density. `data` is a tuple, the values and perhaps the condition; `weight` has a row for training and one for stopping. Keeps the step that did best on the second. With `batch` in the settings, a step sees that many rows, drawn again each time, and the stop always the same ones."""
    many = len(data[0])
    size = settings.get("batch")
    order = (
        None if size is None else jr.permutation(jr.fold_in(key, 0), many)[: 2 * size]
    )
    params, static = eqx.partition(
        flow,
        eqx.is_inexact_array,
        is_leaf=lambda x: isinstance(x, paramax.NonTrainable),
    )
    adam = optax.chain(
        optax.clip_by_global_norm(settings["clip"]), optax.adam(settings["rate"])
    )

    def loss(p, w, rows):
        now = data if rows is None else tuple(d[rows] for d in data)
        w = w if rows is None else w[rows]
        ld = density(eqx.combine(p, static), *now)
        return -(w * ld).sum() / w.sum()

    def step(state, n):
        p, opt, best, low = state
        rows = (
            None
            if size is None
            else jr.randint(jr.fold_in(key, n + 1), (size,), 0, many)
        )
        value, slope = jax.value_and_grad(loss)(p, weight[0], rows)
        away = loss(p, weight[1], order)
        better = away < low
        best = jax.tree.map(lambda a, b: jnp.where(better, a, b), p, best)
        change, opt = adam.update(slope, opt, p)
        return (
            optax.apply_updates(p, change),
            opt,
            best,
            jnp.where(better, away, low),
        ), (value, away)

    (_, _, best, _), path = jax.lax.scan(
        step,
        (params, adam.init(params), params, jnp.inf),
        jnp.arange(settings["steps"]),
    )
    return eqx.combine(best, static), path


def drawn(flow, key, condition):
    """A draw from the flow for each row of the condition."""
    law = paramax.unwrap(flow)
    keys = jr.split(key, len(condition))
    return jax.vmap(lambda k, c: law.sample(k, (), c))(keys, condition)


def stages(flow, z, condition):
    """Where the points of the base are after each layer of a flow for two values: (layer, point, 2). The layers swap the two values, and here that is undone."""
    layers = paramax.unwrap(flow).bijection.bijection.bijection
    many = jax.tree.leaves(eqx.filter(layers, eqx.is_array))[0].shape[0]
    arrays, rest = eqx.partition(layers, eqx.is_array)
    out = [z if many % 2 == 0 else z[:, ::-1]]
    now = z
    for n in reversed(range(many)):
        layer = eqx.combine(jax.tree.map(lambda a, n=n: a[n], arrays), rest)
        now = jax.vmap(lambda p, layer=layer: layer.inverse(p, condition))(now)
        out.append(now if n % 2 == 0 else now[:, ::-1])
    return jnp.stack(out)
