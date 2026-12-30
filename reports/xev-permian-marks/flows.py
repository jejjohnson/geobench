"""Three laws for marks: a normal law, a mixture of normals, and a Gaussianization flow.

They see standardised logarithms of the marks. Many fits run side by side: each has its
own weights, 1 for a mark that it learns from and 0 for the others.
"""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import paramax
from gauss_flows_models.flows import gaussianization_flow
from jax.scipy.special import logsumexp

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def average(values, weights):
    return (values * weights).sum() / weights.sum()


def normal_logp(x, w):
    """log N(x; mean, covariance) at every row, from the rows with a weight."""
    mean = (w[:, None] * x).sum(0) / w.sum()
    off = x - mean
    cover = (w[:, None] * off).T @ off / w.sum()
    root = jnp.linalg.cholesky(cover)
    z = jax.scipy.linalg.solve_triangular(root, off.T, lower=True)
    D = x.shape[1]
    return (
        -0.5 * (z**2).sum(0)
        - jnp.log(jnp.diag(root)).sum()
        - 0.5 * D * jnp.log(2 * jnp.pi)
    )


def mixture_logp(x, w, key, parts):
    """The same from a mixture of `parts` normals, by expectation and maximisation."""
    N, D = x.shape
    first = jax.random.choice(key, N, (parts,), p=w / w.sum())
    state = (
        jnp.full(parts, -jnp.log(parts)),
        x[first],
        jnp.broadcast_to(jnp.eye(D), (parts, D, D)),
    )

    def each(state):
        share, mean, cover = state
        root = jnp.linalg.cholesky(cover)
        off = x[None] - mean[:, None]
        z = jax.vmap(
            lambda r, o: jax.scipy.linalg.solve_triangular(r, o.T, lower=True)
        )(root, off)
        size = jnp.log(jnp.diagonal(root, axis1=1, axis2=2)).sum(1)
        return (
            share[:, None]
            - 0.5 * (z**2).sum(1)
            - size[:, None]
            - 0.5 * D * jnp.log(2 * jnp.pi)
        )

    def step(state, _):
        logp = each(state)
        belongs = jnp.exp(logp - logsumexp(logp, 0)) * w
        n = belongs.sum(1) + CONFIG["fewest"]
        mean = belongs @ x / n[:, None]
        off = x[None] - mean[:, None]
        cover = jnp.einsum("kn,kni,knj->kij", belongs, off, off) / n[:, None, None]
        cover = cover + CONFIG["floor"] * jnp.eye(D)
        return (jnp.log(n / n.sum()), mean, cover), None

    state, _ = jax.lax.scan(step, state, None, length=CONFIG["em_steps"])
    return logsumexp(each(state), 0)


def fresh(key, D):
    """A flow with random weights, as what is trained and the rest.

    In one dimension one layer is a mixture of normals.
    """
    flow = gaussianization_flow(
        key,
        n_dims=D,
        n_layers=1 if D == 1 else CONFIG["layers"],
        n_components=CONFIG["parts"],
    )
    # the cloud at the end stays the standard one
    flow = eqx.tree_at(lambda f: f.base_dist, flow, replace_fn=paramax.non_trainable)
    return eqx.partition(flow, eqx.is_inexact_array)


def flow_fit(x, w, check, params, static):
    """A flow fitted to the rows with a weight in `w`, stopped where `check` is best.

    Returns:
        The parameters of the flow, and its log-density at every row.
    """
    rule = optax.adam(CONFIG["rate"])

    def logp(params):
        return eqx.combine(params, static).log_prob(x)

    def loss(params):
        each = logp(params)
        return -average(each, w), -average(each, check)

    def step(state, _):
        params, memory, best, lowest = state
        (_, here), grad = jax.value_and_grad(loss, has_aux=True)(params)
        better = here < lowest
        best = jax.tree.map(lambda a, b: jnp.where(better, a, b), params, best)
        move, memory = rule.update(grad, memory, params)
        return (
            optax.apply_updates(params, move),
            memory,
            best,
            jnp.minimum(here, lowest),
        ), None

    start = (params, rule.init(params), params, jnp.inf)
    (_, _, best, _), _ = jax.lax.scan(step, start, None, length=CONFIG["steps"])
    return best, logp(best)


@partial(jax.jit, static_argnames="parts")
def simple_laws(x, w, check, keys, parts):
    """The normal law and the mixture, fitted to each row of weights.

    They have no use for a check, except to choose how many parts a mixture has. So in
    the end they learn from the marks of the check too.
    """
    whole = w + check
    fitted, tried = [], []
    for k in parts:
        fit = jax.vmap(lambda w, key, k=k: mixture_logp(x, w, key, k))
        tried.append(jax.vmap(average)(fit(w, keys), check))
        fitted.append(fit(whole, keys))
    which = jnp.argmax(jnp.stack(tried), 0)
    return {
        "normal": jax.vmap(lambda w: normal_logp(x, w))(whole),
        "mixture": jnp.stack(fitted)[which, jnp.arange(len(which))],
    }, which


def flow_laws(x, w, check, keys):
    """A flow fitted to each row of weights: the parameters, the rest, the log-density."""
    made = [fresh(key, x.shape[1]) for key in keys]
    params = jax.tree.map(lambda *leaves: jnp.stack(leaves), *[p for p, _ in made])
    static = made[0][1]
    fit = jax.jit(jax.vmap(lambda w, c, p: flow_fit(x, w, c, p, static)))
    best, logp = fit(w, check, params)
    return best, static, logp
