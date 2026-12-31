"""Tutorial 24.5: the quakes of Central Italy in time, the quakes that a network misses after a strong one, numbers borrowed from older sequences, and made quakes.

Every quake has children: how many depends on its magnitude, and when follows Omori and Utsu, as in ETAS (tutorial 22.3), here without places. Times are in days, magnitudes are counted from the smallest one that is read.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.scipy.stats import norm
from quakes import START, one_each, table_of_quakes
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
SMALLEST, TOP = CONFIG["smallest"], CONFIG["largest"] - CONFIG["smallest"]
COUNTED = CONFIG["counted"] - SMALLEST
MISSED, BORROW = CONFIG["missed"], CONFIG["borrow"]
_low, _high, _many = CONFIG["rates"]
RATES = np.geomspace(_low, _high, _many)
PUBLISHED = np.array([CONFIG["published"][k] for k in ("a", "b", "log10_c", "p")]).T
AHEAD, WAYS = CONFIG["ahead"], CONFIG["ways"]
PAD = 256  # records are filled up to a multiple of this, so that few sizes are compiled


class Record(NamedTuple):
    """`time` [n] and `size` [n] above the smallest magnitude, in the order of time."""

    time: np.ndarray
    size: np.ndarray

    def before(self, day):
        return Record(self.time[self.time < day], self.size[self.time < day])

    def between(self, start, end):
        keep = (self.time >= start) & (self.time < end)
        return Record(self.time[keep], self.size[keep])


class Numbers(NamedTuple):
    """The numbers of the model in their own units, from the ones that are searched."""

    background: jax.Array  # quakes a day
    children: jax.Array  # of a quake of the smallest magnitude
    by_size: jax.Array
    c: jax.Array  # days
    theta: jax.Array
    beta: jax.Array
    seen: jax.Array  # G: a day after a quake of magnitude m, those from m − G on are seen


def numbers(q, lib=jnp, ends=True):
    """The second number that is searched is the log-odds of n, the children of a quake on average over all sizes. So n stays below 1, and every family ends. Without `ends` it's log n, and n can be anything."""
    background, odds, by_size, c, theta, beta, seen = q
    beta = lib.exp(beta)
    children = lib.exp(-lib.logaddexp(0.0, -odds) if ends else odds) / richer(by_size, beta, lib)
    return Numbers(lib.exp(background), children, by_size, lib.exp(c), lib.exp(theta), beta, seen)


def richer(by_size, beta, lib=jnp):
    """How many times the children of the smallest quakes a quake has on average over all sizes: ∫ exp(αx) p(x) dx."""
    r = by_size - beta
    r = lib.where(lib.abs(r) < 1e-6, 1e-6, r)
    return beta * lib.expm1(r * TOP) / r / -lib.expm1(-beta * TOP)


def days_since(when):
    return (pd.Timestamp(when) - START) / pd.Timedelta("1D")


SHOCKS = {name: days_since(when) for name, when in CONFIG["shocks"].items()}


def moments():
    """The shock and the hours after it of every forecast. After Norcia nobody asks about Visso any more."""
    late = lambda name, h: name == "Visso" and SHOCKS[name] + h / 24 > SHOCKS["Norcia"]
    return [(name, h) for name in SHOCKS for h in CONFIG["hours"] if not late(name, h)]


def all_quakes():
    """Every quake of the catalogue. Of one that was counted twice, the first time and the larger size. Norcia has the magnitude of other catalogues."""
    table = table_of_quakes()
    table = table[table.mw >= SMALLEST]
    days = table.day.to_numpy()
    time = one_each(days)
    size = np.full(len(time), -np.inf)
    which = np.searchsorted(time, days, side="right") - 1
    np.maximum.at(size, which, table.mw.to_numpy())
    change = CONFIG["other_magnitude"]
    gap = np.abs(time - days_since(change["when"]))
    if gap.min() > change["within"] / 86400:
        raise ValueError("there's no quake at that time")
    size[gap.argmin()] = change["magnitude"]
    return Record(time, size - SMALLEST)


def what_came(record, day):
    """How many quakes are counted in the days ahead, and the largest of them."""
    after = record.between(day, day + AHEAD)
    return dict(came=int((after.size >= COUNTED).sum()), largest=float(after.size.max(initial=0.0) + SMALLEST))


# ---- the likelihood


class Data(NamedTuple):
    """The quakes and the points of an integral in one line of time, filled up with quakes that weigh nothing."""

    time: jax.Array
    size: jax.Array
    real: jax.Array
    hiding: jax.Array  # the last strong quakes: time and size, [b, 2]
    end: float


def filled(record, end, start=0.0):
    """The quakes before `end`, and points where the share of missed quakes is integrated: many right after a strong quake."""
    record = record.before(end)
    late = np.concatenate([[0.0], np.geomspace(MISSED["soonest"], MISSED["until"], MISSED["points"])])
    strong = record.time[record.size >= MISSED["from"] - SMALLEST]
    points = np.unique(np.clip(np.append((strong[:, None] + late).ravel(), [start, end]), start, end))
    time = np.concatenate([record.time, points])
    size = np.concatenate([record.size, np.zeros(len(points))])
    real = np.arange(len(time)) < len(record.time)
    order = np.argsort(time, kind="stable")
    rest = -len(time) % PAD
    hides = record.size >= MISSED["by"] - SMALLEST
    hiding = np.stack([record.time[hides], record.size[hides]], 1)
    pad = np.tile([1e9, 0.0], (-len(hiding) % 32 if len(hiding) else 32, 1))
    return Data(
        np.append(time[order], np.full(rest, end)),
        np.append(size[order], np.zeros(rest)),
        np.append(real[order], np.zeros(rest, bool)),
        np.concatenate([hiding, pad]),
        float(end),
    )


def omori(u, v):
    """The share of the children that have come after u days."""
    return -jnp.expm1(-v.theta * jnp.log1p(jnp.maximum(u, 0.0) / v.c))


def rates(v, data):
    """λ at each time, from the quakes before it, and ∫ λ from there to the next time. The power law is a sum of exponentials, (1 + u/c)^(−1−θ) = Σ wⱼ exp(−rⱼ u), so one pass over the record does."""
    rc = RATES * v.c
    weight = jnp.exp((1 + v.theta) * jnp.log(rc) - rc - jax.lax.lgamma(1 + v.theta))
    weight /= (weight / RATES).sum()  # every child comes once, also where the grid is too coarse for the law
    births = jnp.where(data.real, v.children * jnp.exp(v.by_size * data.size), 0.0)

    def step(state, row):
        gap, born = row
        left = jnp.exp(-RATES * gap)
        after = state + born
        return after * left, (state @ weight, after @ (weight * (1 - left) / RATES))

    gaps = jnp.diff(data.time, append=data.time[-1])
    _, (now, until_next) = jax.lax.scan(step, jnp.zeros(len(RATES)), (gaps, births))
    return v.background + now, v.background * gaps + until_next


def edge(v, data, at):
    """The magnitude (above the smallest) that a quake needs to be seen at these times: m − G − 0.75 log₁₀ t after a quake of size m, for the one that hides most."""
    u = at[:, None] - data.hiding[None, :, 0]
    past = u > 1e-9
    late = jnp.log10(jnp.where(past, jnp.maximum(u, MISSED["soonest"]), 1.0))
    return jnp.where(past, data.hiding[:, 1] - v.seen - MISSED["slope"] * late, -9.0).max(1)


def share_seen(v, m):
    """∫ β exp(−βx) Φ((x − m)/σ) dx, the share of the quakes that are seen when the edge is at m."""
    s, b = MISSED["soft"], v.beta
    larger = jnp.exp(-b * m + (b * s) ** 2 / 2 + norm.logcdf(m / s - b * s))
    return jnp.minimum(norm.cdf(-m / s) + larger, 1.0)


def log_likelihood(q, data, misses=True, ends=True):
    """Σ log λ(t) p(x) Φ((x − m(t))/σ) − ∫ λ(t) × (the share that is seen) dt."""
    v = numbers(q, ends=ends)
    rate, between = rates(v, data)
    logs = jnp.log(rate) + q[5] - v.beta * data.size - jnp.log(-jnp.expm1(-v.beta * TOP))
    if misses:
        logs += norm.logcdf((data.size - edge(v, data, data.time)) / MISSED["soft"])
        middle = (data.time[1:] + data.time[:-1]) / 2
        between = between[:-1] * share_seen(v, edge(v, data, middle))
    return jnp.where(data.real, logs, 0.0).sum() - between.sum()


# ---- what older sequences say


def usable(raw):
    """a, b, c and p from rows of a, b, log₁₀ c and p, [n, 4]. b has a lower end, so that large quakes stay rare."""
    a, b, log_c, p = np.asarray(raw).T
    return a, np.maximum(b, CONFIG["published"]["least_b"]), 10**log_c, p


def published(many, rng):
    """Draws of a, b, c, p of Reasenberg and Jones for an Italian sequence."""
    return usable(rng.normal(*PUBLISHED, (many, 4)))


def quakes_after(p4, above, start, end):
    """How many quakes the published law expects between two times after a shock, from a magnitude that is `above` lower on: 10^(a + b·above) ∫ (t + c)^(−p) dt."""
    a, b, c, p = p4
    q = np.where(np.abs(1 - p) < 1e-6, 1e-6, 1 - p)
    return 10 ** (a + b * above) * ((end + c) ** q - (start + c) ** q) / q


_grid = jnp.concatenate([jnp.zeros(1), jnp.geomspace(1e-4, BORROW["days"][-1], BORROW["points"])])


def family(q):
    """The quakes in the family of one shock, children of children too, up to each time of a grid. A renewal equation: N(t) = K G(t) + n ∫ G(t − s) dN(s)."""
    v = numbers(q)
    n = v.children * richer(v.by_size, v.beta)
    middle = (_grid[1:] + _grid[:-1]) / 2
    own = v.children * jnp.exp(v.by_size * (BORROW["after"] - SMALLEST)) * omori(_grid[1:], v)
    lower = jnp.tril(jnp.ones((len(middle),) * 2)) - n * omori(_grid[1:, None] - middle, v)
    steps = jax.scipy.linalg.solve_triangular(lower, own, lower=True)
    return jnp.concatenate([jnp.zeros(1), jnp.cumsum(steps)])


def prior(name):
    """The mean and the covariance of a prior of the settings."""
    middle, width = np.array([CONFIG[name][k] for k in CONFIG["names"]]).T
    return middle, np.diag(width**2)


def log_normal(x, middle, spread):
    away = x - middle
    return -0.5 * np.einsum("ni,ij,nj->n", away, np.linalg.inv(spread), away)


def births(q):
    """The logs of the quakes in the family of one shock between the days of the settings, [n, spans]."""
    run, days = jax.jit(jax.vmap(family)), BORROW["days"]
    up_to = np.concatenate([run(part) for part in np.array_split(q, max(len(q) // 1000, 1))])
    at = np.array([np.interp(days, _grid, one) for one in up_to])
    return np.log(np.maximum(np.diff(at), 1e-9))


def published_births(many, rng):
    """The same from the published law, [n, spans]."""
    days, above = np.array(BORROW["days"]), BORROW["after"] - SMALLEST
    p4 = published(many, rng)
    spans = [quakes_after(p4, above, s, e) for s, e in zip(days[:-1], days[1:], strict=True)]
    return np.log(np.maximum(spans, 1e-9)).T


def borrowed(rng):
    """A prior of the seven numbers whose families are like the published ones: a mean and a covariance, and how many draws it rests on.

    Draws of the wide prior weigh what the published law says of their families over what the wide prior says of them, so that the wide prior has no say where the published law has one.
    """
    many = BORROW["draws"]
    says = published_births(many, rng)
    q = rng.multivariate_normal(*prior("wide"), many)
    own = births(q)
    own_variance = BORROW["own"] * np.eye(says.shape[1])
    log_w = log_normal(own, says.mean(0), np.cov(says.T) + own_variance)
    log_w -= log_normal(own, own.mean(0), np.cov(own.T) + own_variance)
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    return w @ q, np.cov(q.T, aweights=w), float(1 / (w**2).sum())


# ---- the posterior


def _loss(q, data, middle, precise, misses, ends):
    away = q - middle
    return 0.5 * away @ precise @ away - log_likelihood(q, data, misses, ends)


_slopes = jax.jit(jax.value_and_grad(_loss), static_argnums=(4, 5))
_bends = jax.jit(jax.hessian(_loss), static_argnums=(4, 5))
_losses = jax.jit(jax.vmap(_loss, (0, None, None, None, None, None)), static_argnums=(4, 5))


def posterior(belief, data, seeds, misses=True, ends=True):
    """Draws of the numbers given the record, [n, 7], drawn from a list of seeds, and how many independent ones they are worth."""
    middle, spread = belief
    rest = (data, np.asarray(middle), np.linalg.inv(spread), misses, ends)
    how = CONFIG["posterior"]
    found = minimize(
        lambda q: [np.asarray(v, float) for v in _slopes(q, *rest)],
        middle,
        jac=True,
        method="L-BFGS-B",
    )
    value, turn = np.linalg.eigh(np.asarray(_bends(found.x, *rest)))
    wide = (turn / np.maximum(value, how["bend"])) @ turn.T
    batches = lambda q: np.array_split(q, len(q) // how["batch"])
    for times in how["times"]:  # a short record leaves an odd shape, which takes more points
        try:
            return weighted_draws(
                lambda q: -np.concatenate([_losses(b, *rest) for b in batches(q)]),
                found.x,
                wide,
                np.random.default_rng([*seeds, times]),
                proposed=[times * n for n in how["proposed"]],
                least=how["least"],
            )
        except ValueError as error:
            last = error
    raise last


def fitted(way, belief, data, seeds):
    """The draws of one way of the settings: with or without borrowed numbers, with or without the missed quakes counted, and with families that may never end."""
    before = belief if way in WAYS["borrow"] else prior("vague")
    return posterior(before, data, seeds, way in WAYS["count_missed"], way not in WAYS["endless"])


# ---- made quakes


def make(v, past, start, end, rng):
    """Made quakes from `start` to `end`, given the past, family by family; None if there are too many."""
    until = lambda u: -np.expm1(-v.theta * np.log1p(np.maximum(u, 0.0) / v.c))
    sizes = lambda n: -np.log1p(rng.random(n) * np.expm1(-v.beta * TOP)) / v.beta

    def children(of):
        low, high = until(start - of.time), until(end - of.time)
        mean = v.children * np.exp(v.by_size * of.size) * (high - low)
        many = rng.poisson(np.minimum(mean, 1e9))
        if many.sum() > CONFIG["most"]:
            return None
        who = np.repeat(np.arange(len(many)), many)
        share = low[who] + (high - low)[who] * rng.random(len(who))
        return Record(of.time[who] + v.c * np.expm1(-np.log1p(-share) / v.theta), sizes(len(who)))

    many = rng.poisson(v.background * (end - start))
    fresh = Record(rng.uniform(start, end, many), sizes(many))
    now = children(past)
    if now is None:
        return None
    now = Record(*(np.concatenate(p) for p in zip(fresh, now, strict=True)))
    found, total = [now], len(now.time)
    while len(now.time):
        now = children(now)
        if now is None or total > CONFIG["most"]:
            return None
        found.append(now)
        total += len(now.time)
    made = Record(*(np.concatenate(p) for p in zip(*found, strict=True)))
    order = np.argsort(made.time)
    return Record(made.time[order], made.size[order])


def futures(draws, past, start, end, many, rng, ends=True):
    """How many quakes are counted in each made future, and its largest size. A week with more than `most_counted` has run away, and one that wasn't followed to its end has the largest size, too."""
    count, largest = np.full(many, CONFIG["most_counted"]), np.full(many, TOP)
    for i in range(many):
        made = make(numbers(draws[i % len(draws)], np, ends), past, start, end, rng)
        if made is not None:
            count[i] = min((made.size >= COUNTED).sum(), CONFIG["most_counted"])
            largest[i] = made.size.max(initial=0.0)
    return count, largest


def score(rows, way):
    """How far the middle of a forecast is from what came, as a factor, and how often the range holds it."""
    came = np.array([r["came"] for r in rows])
    low, middle, high = np.array([r[way]["range"] for r in rows]).T
    miss = np.abs(np.log((middle + 1) / (came + 1)))
    return dict(
        factor=float(np.exp(miss.mean())),
        inside=int(((came >= low) & (came <= high)).sum()),
        wide=float(np.exp(np.log((high + 1) / (low + 1)).mean())),
    )
