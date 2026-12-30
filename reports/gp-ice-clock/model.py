"""One GP for a piece of the core, and three ways to ask how good it is.

The kernels: `rough` (Matérn-1/2, red noise), `bends` (Matérn-3/2), `smooth` (RBF) and `two` (a slow and a fast
Matérn-3/2). All have an unknown mean with a wide prior, and noise. The three criteria for the settings:

- `evidence`: log p(y);
- `one`: the sum over the readings of log p(y_n | all others);
- `piece`: the readings are cut into pieces, and it is the sum of log p(y_n | everything outside of its piece).
"""

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
import numpy as np
from jax.scipy.stats import norm
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
NAMES = {
    "rough": ("size", "reach", "noise"),
    "two": ("size", "reach", "noise", "fast_size", "fast_reach"),
}
NAMES |= dict.fromkeys(("bends", "smooth"), NAMES["rough"])


def kernel(kind, s):
    """The kernel, for the logarithms `s` of the settings in the order of NAMES."""
    e = jnp.exp(s)
    if kind == "smooth":
        return kl.RBF(lengthscale=e[1], variance=e[0] ** 2)
    slow = kl.Matern(
        nu=0.5 if kind == "rough" else 1.5, lengthscale=e[1], variance=e[0] ** 2
    )
    return (
        slow + kl.Matern(nu=1.5, lengthscale=e[4], variance=e[3] ** 2)
        if kind == "two"
        else slow
    )


def covariance(kind, s, t):
    """Of the readings: the kernel, the unknown mean and the noise."""
    K = kernel(kind, s)(t[:, None], t[:, None]) + CONFIG["middle"] ** 2
    return K + (jnp.exp(2 * s[2]) + CONFIG["jitter"]) * jnp.eye(len(t))


def evidence(A, y):
    return gi.gaussian_log_prob(
        jnp.zeros(len(y)), lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag), y
    )


def left_out(A, y, length=1):
    """Error and variance of each reading, from everything outside of its piece of `length` readings.

    With P = A⁻¹ and the piece S: the error is (P_SS)⁻¹ (P y)_S, and its covariance (P_SS)⁻¹. No second solve is needed.
    Readings at the end that don't fill a piece are not left out.
    """
    P = jnp.linalg.inv(A)
    a, pieces = P @ y, jnp.arange(len(y) // length * length).reshape(-1, length)

    def piece(i):
        C = jnp.linalg.inv(P[i][:, i])
        return C @ a[i], jnp.diag(C)

    off, var = jax.vmap(piece)(pieces)
    return off.ravel(), var.ravel()


def log_density(off, var):
    return norm.logpdf(off, scale=jnp.sqrt(var))


def score(criterion, kind, s, t, y, length):
    A = covariance(kind, s, t)
    return (
        evidence(A, y)
        if criterion == "evidence"
        else log_density(*left_out(A, y, 1 if criterion == "one" else length)).sum()
    )


slopes = jax.jit(
    jax.value_and_grad(lambda s, *a: -score(*a[:2], s, *a[2:])),
    static_argnums=(1, 2, 5),
)


def fit(criterion, kind, t, y, length=1):
    """The best settings (their logarithms), and their score."""
    names, ends = NAMES[kind], []
    bounds = [np.log(CONFIG["bounds"][k]) for k in names]
    loss = lambda s: tuple(
        np.asarray(v, float)
        for v in slopes(s, criterion, kind, jnp.asarray(t), jnp.asarray(y), length)
    )
    for reach in CONFIG["reaches"]:
        first = np.log([reach if k == "reach" else CONFIG["start"][k] for k in names])
        ends.append(
            minimize(
                loss,
                first,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options=dict(maxiter=CONFIG["steps"]),
            )
        )
    best = min(ends, key=lambda e: e.fun)
    return best.x, -float(best.fun)


def predict(kind, s, t, y, new):
    """Mean and variance of new readings (with their noise)."""
    A = np.asarray(covariance(kind, s, jnp.asarray(np.r_[t, new])))
    N = len(t)
    W = np.linalg.solve(A[:N, :N], A[:N, N:])
    return W.T @ y, np.diag(A[N:, N:]) - np.einsum("ij,ij->j", A[:N, N:], W)
