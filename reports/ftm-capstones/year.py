"""One leak over a year as a chain of days that nobody sees in full: on each day it is off,
or lets go some gas. A look at it reads the gas through a wind that is only roughly known."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from jax.scipy.stats import norm
from shelf import HERE, REPORTS
from scipy.optimize import minimize
from scipy.stats import rice

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
PLUME = read_settings(REPORTS / "ftm-persistency/watch.py")["plume"]
ASSUMED = PLUME["wind"]  # m/s
BARE = read_settings(HERE / "look_landsat.py")["clean"]  # taught Landsat's detector
GRID = jnp.linspace(*np.log(CONFIG["rates"][:2]), CONFIG["rates"][2])  # ln t/h
DAYS = np.arange(CONFIG["first"], CONFIG["last"], dtype="datetime64[D]")


# ---- what the detector makes of a leak
class Reader:
    """The law of a reading r [t/h at 3 m/s] for a leak x in the same unit and a picture
    of noise n: ln r is a bell curve around the middle of our own leaks."""

    def __init__(self, leaks, reads, noise):
        leaks, reads, noise = (jnp.asarray(v) for v in (leaks, reads, noise))
        cost = lambda p: -jnp.mean(self.law(p, leaks, reads, noise))
        start = jnp.array([0.0, 3.0, jnp.log(2.0), 0.0, -1.5, -1.5])
        both = jax.jit(jax.value_and_grad(cost))
        self.p = minimize(both, start, jac=True, method="BFGS").x

    @staticmethod
    def middle(p, leak, noise):
        """Gas that fills the picture counts less, and noise alone reads something."""
        gas = jnp.exp(p[0]) * leak / (1 + leak / jnp.exp(p[1]))
        k = jnp.exp(p[2])
        return (gas**k + (jnp.exp(p[3]) * noise) ** k) ** (1 / k), gas

    @classmethod
    def law(cls, p, leak, read, noise):
        middle, gas = cls.middle(p, leak, noise)
        own, blur = jnp.exp(p[4]), jnp.exp(p[5])
        part = gas / (gas + noise)
        wide = jnp.sqrt((own * part) ** 2 + (blur * (1 - part)) ** 2 + 1e-4)
        return norm.logpdf(jnp.log(read), jnp.log(middle), wide)

    def draw(self, leak, noise, rng):
        middle, gas = (np.asarray(v) for v in self.middle(self.p, leak, noise))
        part = gas / (gas + noise)
        wide = np.hypot(np.exp(self.p[4]) * part, np.exp(self.p[5]) * (1 - part))
        return middle * np.exp(wide * rng.standard_normal(np.shape(middle)))

    def seen(self, leak, noise, times):
        """The chance that a leak reads more than `times` the noise."""
        middle, gas = self.middle(self.p, leak, noise)
        part = gas / (gas + noise)
        wide = jnp.hypot(jnp.exp(self.p[4]) * part, jnp.exp(self.p[5]) * (1 - part))
        return norm.sf(jnp.log(times * noise), jnp.log(middle), wide)

    def invert(self, read, noise):
        """The leak whose middling reading this is."""
        x = np.geomspace(0.01, 200, 2000)
        return np.interp(read, np.asarray(self.middle(self.p, x, noise)[0]), x)


def quarters(hrs, said, count):
    """Winds [m/s] that are as likely as each other when the model says `said`."""
    s = hrs.blur(said)
    at = (np.arange(count) + 0.5) / count
    return rice.ppf(at, hrs.stretch * said / s) * s


# ---- the hidden chain
NAMES = ("middle", "spread", "memory", "spell", "pause")


def steps(h):
    """The chance to go from each state to each in a day. State 0 is off; `h` holds ln of
    the middling rate, its spread, its memory, and the lengths of spells and pauses."""
    mean, sd, tau = h[0], jnp.exp(h[1]), jnp.exp(h[2])
    stop, start = (-jnp.expm1(-jnp.exp(-h[k])) for k in (3, 4))
    keep = jnp.exp(-1 / tau)
    still = norm.logpdf(GRID, mean, sd)
    still = jnp.exp(still - logsumexp(still))
    # a grid that is coarser than a day's change would hold the rate fast
    wide = jnp.maximum(
        sd * jnp.sqrt(1 - keep**2), CONFIG["finest"] * (GRID[1] - GRID[0])
    )
    go = norm.logpdf(GRID[None], mean + keep * (GRID[:, None] - mean), wide)
    go = jnp.exp(go - logsumexp(go, 1, keepdims=True))
    top = jnp.concatenate([jnp.array([1 - start]), start * still])
    rest = jnp.concatenate([jnp.full((len(GRID), 1), stop), (1 - stop) * go], 1)
    return jnp.concatenate([top[None], rest])


def forward(h, looks):
    """The chance of each state on each day, by the looks up to it, and ln of the chance
    of all looks. `looks` is (days, states), ln of what the looks of a day say."""
    step = steps(h)

    def day(now, seen):
        ahead = now @ step
        both = jnp.log(ahead + 1e-300) + seen
        whole = logsumexp(both)
        return jnp.exp(both - whole), (jnp.exp(both - whole), whole)

    first = jnp.zeros(len(GRID) + 1).at[0].set(1.0)
    _, (chance, whole) = jax.lax.scan(day, first, looks)
    return chance, whole.sum()


PRIOR = np.array([CONFIG["prior"][n] for n in NAMES])


def belief(h, looks):
    return forward(h, looks)[1] + norm.logpdf(h, PRIOR[:, 0], PRIOR[:, 1]).sum()


slope = jax.jit(jax.value_and_grad(lambda h, looks: -belief(h, looks)))
bend = jax.jit(jax.hessian(lambda h, looks: -belief(h, looks)))
many = jax.jit(jax.vmap(belief, (0, None)))
chances = jax.jit(jax.vmap(lambda h, looks: forward(h, looks)[0], (0, None)))
moves = jax.jit(jax.vmap(steps))


def posterior(looks, rng, count):
    """Draws of the chain's five numbers: a heavy-tailed cloud around the best ones, each
    weighed by what it is worth; and how many draws that is worth."""
    fun = lambda h: tuple(np.asarray(v, float) for v in slope(h, looks))
    best = min(
        (
            minimize(fun, PRIOR[:, 0] + d, jac=True, method="L-BFGS-B")
            for d in (0, *CONFIG["starts"])
        ),
        key=lambda r: r.fun,
    ).x
    value, axes = np.linalg.eigh(np.asarray(bend(best, looks)))
    value = np.maximum(value, 1 / CONFIG["widest"] ** 2)
    nu, n = CONFIG["tails"], CONFIG["tries"]
    root = axes / np.sqrt(value)
    for _ in range(
        CONFIG["rounds"]
    ):  # the cloud moves to where the last one weighed most
        z = rng.standard_normal((n, 5)) / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
        h = best + CONFIG["wider"] * z @ root.T
        log = np.asarray(many(h, looks)) + 0.5 * (nu + 5) * np.log1p((z**2).sum(1) / nu)
        w = np.exp(log - log.max())
        w /= w.sum()
        worth = float(1 / (w**2).sum())
        flat = (
            np.sqrt(w) / np.sqrt(w).sum()
        )  # milder weights, which few draws can't rule
        best = flat @ h
        root = np.linalg.cholesky(((h - best).T * flat) @ (h - best))
    return h[rng.choice(n, count, p=w)], worth


def days_of(h, looks, rng):
    """For each draw of the five numbers a whole year: the rate on each day, t/h."""
    ahead, step = np.asarray(chances(h, looks)), np.asarray(moves(h))
    count, days, _ = ahead.shape
    state = np.empty((count, days), int)
    pick = lambda p: (
        p.cumsum(1) < rng.random((count, 1)) * p.sum(1, keepdims=True)
    ).sum(1)
    state[:, -1] = pick(ahead[:, -1])
    for t in range(days - 2, -1, -1):
        state[:, t] = pick(ahead[:, t] * step[np.arange(count), :, state[:, t + 1]])
    return np.append(0, np.exp(np.asarray(GRID)))[state]


# ---- the looks
def era5():
    with np.load(HERE / "data/well_weather.npz") as f:
        return dict(f)


def table():
    """Every usable look of the two-band satellites: day, craft, reading, noise and the
    wind of ERA5 in that hour."""
    with np.load(REPORTS / "ftm-persistency/fits/well.npz") as f:
        two = dict(f)
    crafts = json.loads((REPORTS / "ftm-band-ratios/data/desert.json").read_text())
    with np.load(HERE / "fits/landsat.npz") as f:
        land = dict(f)
    rows = [
        dict(day=d, craft=c["craft"], reading=r, noise=n, toward=w)
        for d, c, r, n, w in zip(
            two["days"], crafts, two["well"], two["noise"], two["toward"], strict=True
        )
    ] + [
        dict(day=d, craft="L8", reading=r, noise=n, toward=w)
        for d, r, n, w in zip(
            land["days"],
            land["well"],
            np.median(land["empty"], 1),
            land["toward"],
            strict=True,
        )  # fmt: skip
    ]
    air = era5()
    speed = np.hypot(air["east"], air["north"])
    for r in rows:
        day = f"{r['day'][:4]}-{r['day'][4:6]}-{r['day'][6:]}"
        hour = (np.datetime64(f"{day}T{CONFIG['hour']:02d}") - air["hour"][0]).astype(
            int
        )
        r |= dict(
            day=day,
            reading=float(r["reading"]),
            noise=float(r["noise"]),
            wind=float(speed[hour]),
            blows=float(np.degrees(np.arctan2(air["north"][hour], air["east"][hour]))),
            toward=float(r["toward"]) * 360 / PLUME["directions"],
            usable=bool(r["noise"] <= CONFIG["usable"]),
        )
    return sorted(rows, key=lambda r: (r["day"], r["craft"]))


def evidence(rows, readers, hrs):
    """ln of what the looks say of each state on each day   (days, states)."""
    out = np.zeros((len(DAYS), len(GRID) + 1))
    rates = np.exp(np.asarray(GRID))
    for r in rows:
        k = int((np.datetime64(r["day"]) - DAYS[0]).astype(int))
        reader = readers["L8" if r["craft"] == "L8" else "S2"]
        winds = quarters(hrs, r["wind"], CONFIG["winds"])
        leak = (
            np.append(0, rates)[:, None] * ASSUMED / np.maximum(winds, CONFIG["calm"])
        )
        law = reader.law(reader.p, jnp.asarray(leak), r["reading"], r["noise"])
        out[k] += np.asarray(logsumexp(law, 1)) - np.log(len(winds))
    return out


def quiet():
    """Whether a day is known to be quiet: the days before the leak whose pictures taught
    the detectors the bare ground, and all days after the operator stopped it."""
    out = np.arange(len(DAYS)) >= number(CONFIG["stopped"])
    for day in bare():
        out[number(day)] = True
    return out


def bare():
    """The days whose pictures taught a detector what the ground looks like without gas."""
    days = read_settings(REPORTS / "ftm-persistency/watch.py")["clean"] + BARE
    return [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in days]


def number(day):
    return int((np.datetime64(day) - DAYS[0]).astype(int))


def told(looks, known):
    """`looks`, where the days in `known` can only be quiet."""
    looks = np.where(known[:, None], 0.0, looks)
    looks[known, 1:] = -CONFIG["sure"]
    return looks


class Law:
    """What a whole year is worth under some looks."""

    def __init__(self, rows, readers, hrs, known, rng, count=CONFIG["draws"]):
        looks = jnp.asarray(told(evidence(rows, readers, hrs), known))
        self.h, self.worth = posterior(looks, rng, count)
        self.rates = days_of(self.h, looks, rng)
        self.mass = self.rates.sum(1) * 24 / 1000  # kt
        self.on = (self.rates > 0).mean(1)


def readers():
    """The law of the readings of each kind of satellite, from leaks that were put in and
    from places without one."""
    with np.load(REPORTS / "ftm-persistency/fits/well.npz") as f:
        use, noise, empty = f["usable"], f["noise"], f["empty"]
    made = np.load(REPORTS / "ftm-persistency/fits/planted.npy").astype(float)
    made = made[use[made[:, 0].astype(int)]]
    every = CONFIG["every"]
    still, its = empty[use].ravel()[::every], np.repeat(noise[use], empty.shape[1])
    its = its[::every]
    out = dict(
        S2=Reader(
            np.r_[made[:, 1], 0 * still],
            np.r_[made[:, 2], still],
            np.r_[noise[made[:, 0].astype(int)], its],
        )
    )
    with np.load(HERE / "fits/landsat.npz") as f:
        noise, empty, made = np.median(f["empty"], 1), f["empty"], f["planted"]
    use = (noise <= CONFIG["usable"]) & ~np.isin(
        [str(d) for d in np.load(HERE / "fits/landsat.npz")["days"]],
        BARE,
    )
    its = np.repeat(noise[use], empty.shape[1])
    out["L8"] = Reader(
        np.r_[made[use][..., 0].ravel(), 0 * its],
        np.r_[made[use][..., 1].ravel(), empty[use].ravel()],
        np.r_[np.repeat(noise[use], made.shape[1]), its],
    )
    return out
