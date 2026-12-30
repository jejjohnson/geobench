import warnings

warnings.filterwarnings("ignore")
import numpy as np, jax, jax.numpy as jnp, jax.random as jr

jax.config.update("jax_enable_x64", True)
D = "/mnt/project-files/fully-bayesian-gp/data/co2-mm-mlo.csv"


def co2():
    raw = np.genfromtxt(D, delimiter=",", skip_header=1, usecols=(1, 2))[:732]
    x, y = raw[:, 0], raw[:, 1]
    x0 = x[0]
    t = x - x0
    tr, te = slice(0, 545), slice(545, 732)
    m, s = y[tr].mean(), y[tr].std()
    return (
        jnp.asarray(t[tr]),
        jnp.asarray((y[tr] - m) / s),
        jnp.asarray(t[te]),
        y[te],
        m,
        s,
    )


def rmse_nlpd(mu, var, yte, m, s):
    mu = np.asarray(mu) * s + m
    var = np.asarray(var) * s**2
    if mu.ndim == 1:
        mu, var = mu[None], var[None]
    pm = mu.mean(0)
    r = np.sqrt(np.mean((pm - yte) ** 2))
    from scipy.special import logsumexp

    lp = logsumexp(
        -0.5 * np.log(2 * np.pi * var) - 0.5 * (yte - mu) ** 2 / var, axis=0
    ) - np.log(mu.shape[0])
    return r, -lp.mean()
