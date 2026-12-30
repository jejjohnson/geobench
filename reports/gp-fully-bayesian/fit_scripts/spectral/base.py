import warnings

warnings.filterwarnings("ignore")
import jax, jax.numpy as jnp, jax.random as jr, numpy as np, pandas as pd, optax, time, kernellib as kl, numpyro, numpyro.distributions as dist
from jax.scipy.linalg import solve_triangular, cho_solve
from numpyro.infer import SVI, Trace_ELBO, MCMC, NUTS, init_to_value
from numpyro.infer.autoguide import AutoNormal, AutoMultivariateNormal

jax.config.update("jax_enable_x64", True)
A = "/home/user/w3/azs/gp-spectral/"
T = pd.read_csv(A + "data/tracks.csv")
XY = T[["x_1000km", "y_1000km"]].to_numpy()
sla, raw, rain = (T[k].to_numpy() for k in ("sla_cm", "raw_cm", "rain"))
WIN = np.abs(XY[:, 0]) <= 2.0
MU, SD = np.nanmean(sla), np.nanstd(sla)
FULL = dict(m=(36, 22), L=(10.2, 3.2))
BOX = dict(m=(11, 22), L=(3.0, 3.2))  # same shortest waves in both


def unit(x, g):  # the waves alone, no kernel
    r = 1.0
    for d in (0, 1):
        L, m = g["L"][d], g["m"][d]
        p = jnp.sin(
            jnp.pi * jnp.arange(1, m + 1) * (x[:, d : d + 1] + L) / (2 * L)
        ) / jnp.sqrt(L)
        r = p if d == 0 else (r[:, :, None] * p[:, None, :]).reshape(len(x), -1)
    return r


def amp(h, g):  # sqrt spectral density at each wave
    f = kl.LaplaceEigenfunctionFeatures(g["m"], L=g["L"]).fit(ker(h), jnp.zeros((1, 2)))
    from kernellib._spectral._laplace import _density

    return jnp.concatenate(
        [
            jnp.full(1, jnp.sqrt(h["level_var"])),
            jnp.sqrt(_density(f.kernel, f.frequencies)),
        ]
    )


def ker(h):
    return kl.Matern(
        variance=h["var"], lengthscale=jnp.stack([h["ell_x"], h["ell_y"]]), nu=2.5
    )


def basis(x, g):
    return jnp.concatenate([jnp.ones((len(x), 1)), unit(x, g)], 1)


def pre(x, y, g):
    B = basis(x, g)
    return dict(G=B.T @ B, b=B.T @ y, yy=y @ y, n=len(y))


def evid(h, p, g):
    s = amp(h, g)
    s2 = h["noise_var"]
    b = s * p["b"] / s2
    L = jnp.linalg.cholesky(jnp.eye(len(s)) + s[:, None] * p["G"] * s / s2)
    r = solve_triangular(L, b, lower=True)
    return (
        -0.5 * (p["yy"] / s2 - r @ r)
        - jnp.log(jnp.diag(L)).sum()
        - 0.5 * p["n"] * jnp.log(2 * jnp.pi * s2)
    )


def dense(h, x, y):
    L = jnp.linalg.cholesky(
        ker(h)(x, x) + h["level_var"] + h["noise_var"] * jnp.eye(len(y))
    )
    a = solve_triangular(L, y, lower=True)
    return (
        -0.5 * a @ a - jnp.log(jnp.diag(L)).sum() - 0.5 * len(y) * jnp.log(2 * jnp.pi)
    )


def lap(P, y):
    w = jnp.zeros(P.shape[1])
    for it in range(50):
        p = jax.nn.sigmoid(P @ w)
        H = jnp.eye(len(w)) + P.T @ (P * (p * (1 - p))[:, None])
        s = jnp.linalg.solve(H, P.T @ (y - p) - w)
        w = w + s
        if float(jnp.abs(s).max()) < 1e-8:
            break
    f = P @ w
    p = jax.nn.sigmoid(f)
    H = jnp.eye(len(w)) + P.T @ (P * (p * (1 - p))[:, None])
    return (
        float(
            (y * jax.nn.log_sigmoid(f) + (1 - y) * jax.nn.log_sigmoid(-f)).sum()
            - 0.5 * w @ w
            - 0.5 * jnp.linalg.slogdet(H)[1]
        ),
        it + 1,
        f,
    )


KEYS = ["level_var", "var", "ell_x", "ell_y", "noise_var"]
P0 = dict(level_var=1.0, var=0.6, ell_x=1.2, ell_y=0.5, noise_var=0.1)


def prior(noise=True):
    return {
        k: numpyro.sample(k, dist.LogNormal(-2.0 if k == "noise_var" else 0.0, 1.0))
        for k in KEYS
        if noise or k != "noise_var"
    }


q = lambda v, f=1: [round(float(a) * f, 3) for a in np.percentile(v, [5, 50, 95])]
