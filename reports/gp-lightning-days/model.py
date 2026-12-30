"""The record, and the two forms of the same model: a chain in time (pyrox-ssm) and a grid on the map (pyrox-lgm)."""

import datetime as dt
from pathlib import Path

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pyrox_lgm as lgm
import pyrox_ssm as ps
from kernellib.functional import matern_kernel

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
FIRST, SEED = dt.date(*CONFIG["first"]), CONFIG["seed"]
YEAR = 2 * np.pi / 365.25  # radians a day
LIKELIHOOD = lgm.Bernoulli()  # P(yes) = 1 / (1 + exp(-f))
WIDE = CONFIG["wide"]  # prior variance of each of the five numbers of the season
EDGE = CONFIG["edge"]  # km of extra grid around the cells
SPACING = CONFIG["spacing"]  # km between the nodes of the grid


# ---- the record
def record():
    """`struck` (days, rows, columns), the days with a file, and the cells in km from the south-western one."""
    z = np.load(HERE / "data/lightning.npz")
    shape = len(z["seen"]), len(z["lat"]), len(z["lon"])
    struck = np.unpackbits(z["struck"], count=int(np.prod(shape))).reshape(shape)
    east = (z["lon"] - z["lon"][0]) * 111.2 * np.cos(np.radians(28.5))
    north = (z["lat"] - z["lat"][0]) * 111.2
    km = np.stack([np.tile(east, shape[1]), np.repeat(north, shape[2])], -1)
    return dict(
        struck=struck,
        seen=z["seen"].astype(bool),
        lat=z["lat"],
        lon=z["lon"],
        km=km,
        thunder=z["thunder"],
        pads=tuple(int(v) for v in z["pads"]),
    )


def at_the_pads(z):
    return z["struck"][:, z["pads"][0], z["pads"][1]].astype(float), z["seen"]


def day(year, month, date=1):
    return (dt.date(year, month, date) - FIRST).days


def of_the_month(z, year, month):
    """Days with lightning in each cell, and the days with a file."""
    days = slice(day(year, month), day(year + month // 12, month % 12 + 1))
    return z["struck"][days][z["seen"][days]].sum(0).ravel().astype(float), float(
        z["seen"][days].sum()
    )


# ---- the chain
def season(times):
    """The five columns of the season: a level, a yearly wave and a half-yearly one."""
    return jnp.stack(
        [jnp.ones_like(times)]
        + [wave(k * YEAR * times) for k in (1, 2) for wave in (jnp.cos, jnp.sin)],
        1,
    )


def chain(theta, times, *, beta=None, order=1):
    """Season plus weather, as states. theta = log size, log memory (days). With `beta` the season is a known mean."""
    weather = ps.MaternSDE(jnp.exp(2 * theta[0]), jnp.exp(theta[1]), order=order)
    if beta is not None:
        return ps.MarkovGPPrior(weather, times, mean_fn=lambda t: season(t) @ beta)
    waves = tuple(
        ps.CosineSDE(jnp.asarray(WIDE), jnp.asarray(YEAR * k)) for k in (1, 2)
    )
    return ps.MarkovGPPrior(
        ps.SumSDE((ps.ConstantSDE(jnp.asarray(WIDE)), *waves, weather)), times
    )


def covariance(theta, times):
    """The same prior as a dense matrix."""
    weather = matern_kernel(
        times[:, None], times[:, None], jnp.exp(2 * theta[0]), jnp.exp(theta[1]), 1.5
    )
    return weather + WIDE * season(times) @ season(times).T


LAPLACE = ps.LaplaceMarkovInference()


def ep(damping=0.5, order=20, rounds=300):
    return ps.ExpectationPropagationMarkov(
        damping=damping,
        max_iter=rounds,
        evidence="ep",
        integrator=gi.GaussHermiteIntegrator(order=order),
    )


def fit(theta, times, y, seen, how, beta=None):
    return chain(theta, times, beta=beta).condition_nongauss(
        LIKELIHOOD, y, strategy=how, mask=seen
    )


def averaged(mean, var, order=40):
    """P(yes) under a Gaussian for f."""
    x, w = np.polynomial.hermite_e.hermegauss(order)
    return jax.nn.sigmoid(
        jnp.asarray(mean)[..., None] + jnp.sqrt(jnp.asarray(var))[..., None] * x
    ) @ (w / w.sum())


# ---- the map
def field_prior():
    return lgm.PCMatern(50.0, 0.05, 3.0, 0.05, d=2)


def lattice(km):
    return tuple(
        int(np.ceil((km[:, a].max() - km[:, a].min() + 2 * EDGE) / SPACING)) + 1
        for a in (0, 1)
    )


def on_the_map(km):
    """A Matérn-1 field on a grid of nodes: P(range < 50 km) = P(size > 3) = 0.05."""
    return lgm.LGM(
        components=(
            lgm.SPDE(
                grid=lattice(km), spacing=SPACING, name="field", prior=field_prior()
            ),
        ),
        likelihood=lgm.Binomial(),
    )


def counts(km, k, n, origin=None):
    """The table that pyrox-lgm reads. The offset is the logit of the overall share."""
    k, n = np.asarray(k, float), np.broadcast_to(np.asarray(n, float), np.shape(k))
    share = k.sum() / n.sum()
    start = km.min(0) if origin is None else origin
    return dict(
        y=k,
        n_trials=n,
        field=km - start + EDGE,
        offset=np.full(len(k), np.log(share / (1 - share))),
    )


# ---- the exact answer, slowly
def draws(
    key,
    mean,
    cov,
    information,
    precision,
    score,
    start_mean,
    keep=CONFIG["keep"],
    thin=CONFIG["thin"],
    warm=CONFIG["warm"],
):
    """Draws of p(f | data) for f ~ N(mean, cov), by elliptical slice sampling around a Gaussian that is already close.

    That Gaussian has the sites (information, precision). The ellipse is drawn from it, and the slice corrects with
    log p(y | f) minus the log of the sites, so the draws are exact whatever the sites are.
    """
    seat = gi.site_posterior(
        mean,
        lx.MatrixLinearOperator(cov, lx.positive_semidefinite_tag),
        information,
        precision,
    )
    L = jnp.linalg.cholesky(seat.covariance().as_matrix() + 1e-9 * jnp.eye(len(mean)))
    m = seat.mean
    left = lambda u: (
        lambda f: score(f) - (information * f - 0.5 * precision * f**2).sum()
    )(m + L @ u)

    def move(state, key):
        u, value = state
        a, b, c = jax.random.split(key, 3)
        v, bar = jax.random.normal(a, u.shape), value + jnp.log(jax.random.uniform(b))
        angle = jax.random.uniform(c, maxval=2 * jnp.pi)

        def shrink(s):
            k, angle, low, high, *_ = s
            k, sub = jax.random.split(k)
            low, high = (
                jnp.where(angle < 0, angle, low),
                jnp.where(angle < 0, high, angle),
            )
            angle = jax.random.uniform(sub, minval=low, maxval=high)
            w = u * jnp.cos(angle) + v * jnp.sin(angle)
            return k, angle, low, high, w, left(w)

        w = u * jnp.cos(angle) + v * jnp.sin(angle)
        out = jax.lax.while_loop(
            lambda s: s[5] < bar,
            shrink,
            (c, angle, angle - 2 * jnp.pi, angle, w, left(w)),
        )
        return (out[4], out[5]), None

    def several(state, key):
        state, _ = jax.lax.scan(move, state, jax.random.split(key, thin))
        return state, m + L @ state[0]

    a, b = jax.random.split(key)
    u = jnp.zeros(len(mean))
    state, _ = jax.lax.scan(move, (u, left(u)), jax.random.split(a, warm))
    return jax.lax.scan(several, state, jax.random.split(b, keep))[1]


def split_rhat(chains):
    """How far the chains (C, S, N) disagree: 1 is perfect."""
    c = np.concatenate(
        np.split(np.asarray(chains)[:, : chains.shape[1] // 2 * 2], 2, axis=1)
    )
    return float(np.sqrt(1 + c.mean(1).var(0, ddof=1) / c.var(1, ddof=1).mean(0)).max())
