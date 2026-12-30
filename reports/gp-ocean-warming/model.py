"""The buoy, the heat that goes into the sea, and the model: a mean that is physics, and a Gaussian process for the rest.

    T(t) = T₀ + M(t; h) − c W(t) + b t + f(t) + ε,   M(t; h) = H_h(t) / h

H_h is the heat that has gone into the water since 1 June and stayed above the depth h, in K m, and W the work of the
wind. T₀, c and the drift b have wide Gaussian priors and are integrated out as part of the kernel; h is on a grid.
"""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent
YEARS = CONFIG["years"]  # with thermometers on the wire all summer
SUMMER, LONGER = (
    CONFIG["summer"],
    CONFIG["longer"],
)  # days from 1 June: to the end of August, and to 21 September
HEAT_CAPACITY = 1025 * 3990.0  # J per m³ and K
ALBEDO, EMISSIVITY, STEFAN = CONFIG["albedo"], CONFIG["emissivity"], CONFIG["stefan"]
DEEP_LIGHT, FADES = (
    CONFIG["deep_light"],
    CONFIG["fades"],
)  # clear water of type II: this share of the sunlight fades with this depth, in m
FOG = CONFIG[
    "fog"
]  # humidity in % when the sensor sends nothing: it does so on foggy days
COLDER = CONFIG["colder"]  # K below the surface: the end of the mixed layer
DEPTHS = np.exp(
    np.linspace(*np.log(CONFIG["depths"][:2]), CONFIG["depths"][2])
)  # the grid over h, in m; equal weights are a flat prior on log h
LEVEL, LEVEL_SD, STIR_SD = (
    CONFIG["level"],
    CONFIG["level_sd"],
    CONFIG["stir_sd"],
)  # the wide priors: T₀ in °C, and c in °C for a day with 10 m/s
JITTER = CONFIG["jitter"]
MODELS = CONFIG["models"]


# ---- the heat that goes in
def vapour(celsius):
    return 6.112 * np.exp(17.67 * celsius / (celsius + 243.5))


def turbulent(wind, sea, air, humidity, pressure, high=4.0, low=3.0):
    """Sensible and latent heat flux upward, W/m², by the bulk formulas of COARE 3.0 (Fairall et al. 2003)."""

    def shape(
        zeta, power, slope
    ):  # the stability functions of wind (1/4) and of heat (1/2)
        x = (1 - 15 * np.minimum(zeta, 0)) ** power
        free = 2 * np.log((1 + x) / 2) + (
            np.log((1 + x * x) / 2) - 2 * np.arctan(x) + np.pi / 2
            if power == 0.25
            else 0
        )
        z = np.maximum(zeta, 0)
        stable = -(
            (1 + slope * z) ** (1 if power == 0.25 else 1.5)
            + 0.6667 * (z - 14.28) / np.exp(np.minimum(50, 0.35 * z))
            + 8.525
        )
        return np.where(zeta < 0, free, stable)

    k, g, kelvin = 0.4, 9.81, air + 273.15
    wet = 0.98 * vapour(sea)
    q_sea, q_air = (
        622e-3 * e / (pressure - 0.378 * e) for e in (wet, vapour(air) * humidity / 100)
    )
    density, nu = (
        pressure * 100 / (287.1 * kelvin * (1 + 0.61 * q_air)),
        1.326e-5 * (1 + 6.542e-3 * air),
    )
    dt, dq, gust = sea - air - 0.0098 * low, q_sea - q_air, np.sqrt(wind**2 + 0.25)
    u, t, q = 0.035 * gust, -0.04 * dt, -0.04 * dq
    for _ in range(12):
        rough = (
            np.clip(0.011 + 0.007 * (wind - 10) / 8, 0.011, 0.018) * u**2 / g
            + 0.11 * nu / u
        )
        rough_q = np.minimum(1.15e-4, 5.5e-5 / (rough * u / nu) ** 0.6)
        virtual = t * (1 + 0.61 * q_air) + 0.61 * kelvin * q
        length = (
            u**2 * kelvin / (k * g * np.where(np.abs(virtual) < 1e-9, 1e-9, virtual))
        )
        u = gust * k / (np.log(high / rough) - shape(high / length, 0.25, 1.0))
        t, q = (
            -d * k / (np.log(low / rough_q) - shape(low / length, 0.5, 2 / 3))
            for d in (dt, dq)
        )
        rise = np.maximum(-g / kelvin * u * virtual, 0)
        gust = np.sqrt(wind**2 + np.maximum(0.2, 1.2 * (600 * rise) ** (1 / 3)) ** 2)
    return -density * 1004.67 * u * t, -density * (2.501 - 0.00237 * sea) * 1e6 * u * q


def record():
    """The whole record: the temperature at 1 m, the net heat and the sunlight that go in (W/m²), and the layer's depth."""
    z = np.load(HERE / "data/papa.npz")
    v = {k: z[k].astype(float) for k in z.files}
    top, five = v["water"][:, 0], v["water"][:, 1]
    sea = np.where(
        np.isfinite(top), top, five
    )  # the upper one was off for ten days in June 2017
    humidity = np.where(np.isfinite(v["humidity"]), v["humidity"], FOG)
    pressure = np.where(np.isfinite(v["pressure"]), v["pressure"], 1013.0)
    with np.errstate(invalid="ignore"):
        sensible, latent = turbulent(v["wind"], sea, v["air"], humidity, pressure)
    sun = (1 - ALBEDO) * v["sunlight"]
    glow = EMISSIVITY * (v["longwave"] - STEFAN * (sea + 273.15) ** 4)
    return v | dict(
        sea=sea,
        sun=sun,
        net=sun + glow - sensible - latent,
        layer=np.array([layer_depth(v["depth"], p) for p in v["water"]]),
    )


def layer_depth(depth, profile, colder=COLDER):
    """Where the water is `colder` than at the top, between the two thermometers around it."""
    ok = np.isfinite(profile)
    z, p = depth[ok], profile[ok]
    below = np.flatnonzero(p < p[0] - colder) if ok.sum() >= 8 and z[0] <= 5 else []
    if not len(below):
        return np.nan
    i = below[0]
    return z[i - 1] + (z[i] - z[i - 1]) * (p[i - 1] - p[0] + colder) / (p[i - 1] - p[i])


def since(values, days):
    """∫ from the first day, in units of a day, with short holes filled by a line."""
    ok = np.flatnonzero(np.isfinite(values))
    v = np.interp(np.arange(len(values)), ok, values[ok])
    return np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) / 2)])[:days]


def summers(r, days=SUMMER, years=YEARS):
    """`y` (S, N) and what the mean is built from: the heat, the part of it that is sunlight, and the wind's work."""
    first = [
        int((np.datetime64(f"{year}-06-01") - np.datetime64("1950-01-01")).astype(int))
        - int(r["day"][0])
        for year in years
    ]
    rows = [slice(a, a + days) for a in first]
    pick = lambda name: np.stack([r[name][s] for s in rows])
    kelvin_metres = 86400 / HEAT_CAPACITY
    out = dict(
        y=pick("sea"),
        layer=pick("layer"),
        water=np.stack([r["water"][s] for s in rows]),
        wind_speed=pick("wind"),
        net=pick("net"),
        sun=pick("sun"),
        fog=~np.isfinite(pick("humidity")),
    )
    out["heat"] = np.stack([since(v, days) for v in out["net"]]) * kelvin_metres
    out["light"] = np.stack([since(v, days) for v in out["sun"]]) * kelvin_metres
    out["wind"] = np.stack([since((v / 10) ** 3, days) for v in out["wind_speed"]])
    return out | dict(
        t=np.arange(days, dtype=float), years=np.array(years), depth=r["depth"]
    )


# ---- the model
def matern(t, u, size, reach):
    d = jnp.sqrt(3.0) * jnp.abs(t[:, None] - u) / reach
    return size**2 * (1 + d) * jnp.exp(-d)


def kept(heat, light, h):
    """H_h: the heat that stays above h. The rest is sunlight that shines through."""
    return heat - DEEP_LIGHT * jnp.exp(-h / FADES) * light


def warming(heat, light, physics):
    """M(t; h) for every h of the grid, (N, G). Without physics it is zero."""
    h = jnp.asarray(DEPTHS)
    return jnp.where(
        physics,
        (heat[:, None] - DEEP_LIGHT * jnp.exp(-h / FADES) * light[:, None]) / h,
        0.0,
    )


def prior(theta, t, wind, windy, drift):
    """Cov of the misfit f and of the integrated columns, without the noise."""
    K = matern(t, t, jnp.exp(theta[0]), jnp.exp(theta[1])) + LEVEL_SD**2
    return (
        K
        + drift**2 * jnp.outer(t, t) / SUMMER**2
        + windy * STIR_SD**2 * jnp.outer(wind, wind)
    )


@partial(jax.jit, static_argnames=("physics",))
def likelihoods(theta, y, seen, t, heat, light, wind, physics, windy, drift):
    """log p(y | h) for every h of the grid. A day that isn't seen becomes a row of the identity, so it says nothing."""
    m = seen * 1.0
    A = prior(theta, t, wind, windy, drift) * jnp.outer(m, m) + jnp.diag(
        jnp.where(seen, jnp.exp(2 * theta[2]) + JITTER, 1.0)
    )
    L = jnp.linalg.cholesky(A)
    left = (jnp.where(seen, y, 0.0) - LEVEL * m)[:, None] - m[:, None] * warming(
        heat, light, physics
    )
    w = jax.scipy.linalg.solve_triangular(L, left, lower=True)
    return (
        -0.5 * (w**2).sum(0)
        - jnp.log(jnp.diag(L)).sum()
        - 0.5 * m.sum() * jnp.log(2 * jnp.pi)
    )


@partial(jax.jit, static_argnames=("physics",))
def evidence(theta, data, seen, physics, windy, drift):
    """log p(y) of each summer: T₀, c and the drift by algebra, and the mean over the grid of h."""
    one = lambda y, s, heat, light, wind: likelihoods(
        theta, y, s, data["t"], heat, light, wind, physics, windy, drift
    )
    q = jax.vmap(one)(data["y"], seen, data["heat"], data["light"], data["wind"])
    return jax.nn.logsumexp(q, axis=1) - jnp.log(len(DEPTHS))


NUMBERS = "y", "heat", "light", "wind", "t"


def seen_days(data, hidden=None):
    ok = np.isfinite(data["y"])
    return ok if hidden is None else ok & ~hidden


def fit(data, seen, model, start=(0.4, 4.0, 0.07)):
    """The size (°C), the reach (days) and the noise (°C) with the highest evidence of all summers together."""
    physics, windy, drift = MODELS[model] if isinstance(model, str) else model
    d = {k: jnp.asarray(np.nan_to_num(data[k])) for k in NUMBERS}
    loss = jax.jit(
        jax.value_and_grad(
            lambda p: (
                -evidence(p, d, jnp.asarray(seen), physics, windy * 1.0, drift).sum()
            )
        )
    )
    r = minimize(
        lambda p: [np.asarray(v, float) for v in loss(p)],
        np.log(start),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-5, 5), (-2, 7), (-6, 2)],
    )
    return r.x, -float(r.fun)


def posterior(theta, data, seen, model, s):
    """p(h | y) on the grid for summer s."""
    physics, windy, drift = MODELS[model] if isinstance(model, str) else model
    d = {k: jnp.asarray(np.nan_to_num(data[k])) for k in NUMBERS}
    q = np.asarray(
        likelihoods(
            theta,
            d["y"][s],
            jnp.asarray(seen[s]),
            d["t"],
            d["heat"][s],
            d["light"][s],
            d["wind"][s],
            physics,
            windy * 1.0,
            drift,
        )
    )
    p = np.exp(q - q.max())
    return p / p.sum()


def quantiles(p, at=(0.025, 0.5, 0.975)):
    return [float(np.interp(a, np.cumsum(p) - 0.5 * p, DEPTHS)) for a in at]


def predict(theta, data, seen, model, s, days):
    """Mean and covariance of new readings on `days`, one mean for each h, and the weights of the h."""
    physics, windy, drift = MODELS[model]
    t, y, ok = jnp.asarray(data["t"]), data["y"][s], np.flatnonzero(seen[s])
    C = np.asarray(prior(theta, t, jnp.asarray(data["wind"][s]), windy * 1.0, drift))
    M = (
        np.asarray(
            warming(
                jnp.asarray(data["heat"][s]), jnp.asarray(data["light"][s]), physics
            )
        )
        + LEVEL
    )
    noise = np.exp(2 * theta[2]) + JITTER
    L = np.linalg.cholesky(C[np.ix_(ok, ok)] + noise * np.eye(len(ok)))
    X, r = (
        np.linalg.solve(L, C[np.ix_(ok, days)]),
        np.linalg.solve(L, y[ok][:, None] - M[ok]),
    )
    return (
        M[days] + X.T @ r,
        C[np.ix_(days, days)] - X.T @ X + noise * np.eye(len(days)),
        posterior(theta, data, seen, model, s),
    )


# ---- a trend with a flat prior
def columns(data, s, physics=True):
    """The table B of a level and a slope on the heat (or on time), (N, 2)."""
    return np.stack(
        [np.ones(len(data["t"])), data["heat"][s] if physics else data["t"]], 1
    )


def gls(y, B, A):
    """β̂ = (Bᵀ A⁻¹ B)⁻¹ Bᵀ A⁻¹ y and its covariance (Bᵀ A⁻¹ B)⁻¹."""
    AB = np.linalg.solve(A, B)
    C = np.linalg.inv(B.T @ AB)
    return C @ (AB.T @ y), C


def readings(theta, t):
    """A: the covariance of the readings, given the trend."""
    return np.asarray(
        matern(jnp.asarray(t), jnp.asarray(t), np.exp(theta[0]), np.exp(theta[1]))
    ) + (np.exp(2 * theta[2]) + JITTER) * np.eye(len(t))


def as_depth(slope, sd):
    """A slope 1/h with two standard errors, as a depth in m."""
    return [
        1 / (slope + 2 * sd),
        1 / slope,
        1 / (slope - 2 * sd) if slope > 2 * sd else float("inf"),
    ]
