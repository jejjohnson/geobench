"""A source that is off, or on at one of a few rates, looked at now and then.

One chain for every source, or a few kinds of source with a chain each. A source is in the
table only because it was seen at least once, and the likelihood knows that.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from drawing_lots import best_fit
from jax.flatten_util import ravel_pytree
from jax.scipy.special import log_ndtr, logsumexp, ndtr
from jax.scipy.stats import norm
from pyrox_xtreme.point_processes.operators import OnOffRateSource
from pyrox_xtreme.point_processes.primitives import panel_forward_filter
from scipy import special

from geobench.tutorials.settings import read_settings

CONFIG = read_settings(__file__)
LEVELS = jnp.asarray(CONFIG["levels"], float)
PRIORS = CONFIG["priors"]


class Told(NamedTuple):
    """What each look says of each state: p(what the look gave | state)   (source, look, state)."""

    days: jnp.ndarray
    given: jnp.ndarray
    empty: jnp.ndarray  # the same if the look had seen nothing
    real: jnp.ndarray


def told(q, panel):
    """The chance of each look's result in every state: off first, then the levels.

    A look at a source that is on at rate Q reads log m ~ N(log Q, r²), and it sees the
    plume with the chance p(m, u) of tutorial 20.1. Off, it sees nothing.
    """
    blur, read = jnp.exp(q["blur"]), jnp.exp(q["read"])
    half = (q["half"] + q["power"] * jnp.asarray(panel.log_wind))[..., None]
    levels = jnp.log(LEVELS)
    top = jax.nn.sigmoid(q["ceiling"])
    chance = top * ndtr((levels - half) / jnp.hypot(blur, read))
    known = jnp.isfinite(panel.log_rate)[..., None]
    logs = jnp.nan_to_num(panel.log_rate)[..., None]
    sized = top * jnp.exp(
        log_ndtr((logs - half) / blur) + norm.logpdf(logs, levels, read)
    )
    seen = jnp.asarray(panel.seen)[..., None]
    on = jnp.where(seen, jnp.where(known, sized, chance), 1 - chance)
    none = jnp.ones_like(half)
    return Told(
        jnp.asarray(panel.days),
        jnp.concatenate([jnp.where(seen, 0.0, 1.0), on], -1),
        jnp.concatenate([none, 1 - chance], -1),
        jnp.asarray(panel.real),
    )


def sources_of(q):
    """The chain of each kind: rates of switching on and off   [1/day], and the levels."""
    pace, on = jnp.exp(q["pace"]), jax.nn.sigmoid(q["duty"])
    weights = jax.nn.softmax(jnp.append(q["levels"], 0.0))
    return jax.vmap(lambda a, b: OnOffRateSource(a, b, weights, LEVELS))(
        pace * on, pace * (1 - on)
    )


def filtered(source, days, given, real):
    """log p(looks), and the chance of each state after every look."""
    return panel_forward_filter(
        source.generator(),
        source.stationary_state_probs(),
        days,
        given,
        real,
        transition_fn=source.transition_matrix,
    )


def by_kind(q, looks):
    """log p(looks | kind) and log P(never seen | kind), each (kind, source)."""

    def of(given):
        def kind(source):
            return jax.vmap(lambda t, e, m: filtered(source, t, e, m)[0])(
                looks.days, given, looks.real
            )

        return jax.vmap(kind)(sources_of(q))

    return of(looks.given), of(looks.empty)


def log_shares(q):
    """The log-share of each kind among all sources, also those that no look ever saw."""
    return jax.nn.log_softmax(jnp.append(q["kinds"], 0.0))


def described(q):
    """What a reader wants to know of each kind: its share of the time on, and days."""
    pace, duty = np.exp(q["pace"]), np.asarray(jax.nn.sigmoid(q["duty"]))
    spell, pause = 1 / (pace * (1 - duty)), 1 / (pace * duty)
    return dict(on=duty, spell=spell, pause=pause, memory=1 / pace)


def loglik(q, panel, listed=True):
    """The log-likelihood of each source, given that it's in the table   (source,)."""
    given, never = by_kind(q, told(q, panel))
    share = log_shares(q)[:, None]
    logs = logsumexp(given + share, 0)
    if listed:
        logs = logs - logsumexp(jnp.log(-jnp.expm1(never)) + share, 0)
    return logs


def logprior(q):
    return sum(norm.logpdf(q[k], *v).sum() for k, v in PRIORS.items() if k in q)


def start(kinds, seed=0):
    """Where the search starts: kinds from slow to fast, the first of them on most of the time."""
    rng = np.random.default_rng(seed)
    q = {k: jnp.asarray(float(v[0])) for k, v in PRIORS.items()}
    first = CONFIG["starts"]
    q["pace"] = jnp.linspace(*first["pace"], kinds) if kinds > 1 else jnp.zeros(1)
    q["duty"] = jnp.linspace(*first["duty"], kinds) if kinds > 1 else jnp.zeros(1)
    q["duty"] = q["duty"] + first["jitter"] * seed * rng.normal(size=kinds)
    q["levels"] = jnp.zeros(len(LEVELS) - 1)
    q["kinds"] = jnp.zeros(kinds - 1)
    return q


@functools.lru_cache
def _slope(kinds, listed):
    _, by_name = ravel_pytree(start(kinds))

    def loss(x, panel, use):
        q = by_name(x)
        return -(use * loglik(q, panel, listed)).sum() - logprior(q)

    return jax.jit(jax.value_and_grad(loss)), by_name


def fitted(panel, kinds, use=None, listed=True, seeds=(0,)):
    """The best fit to the sources that `use` marks, over the starts of `seeds`."""
    use = np.ones(len(panel.days)) if use is None else use
    slope, by_name = _slope(kinds, listed)
    found = [
        best_fit(
            slope, ravel_pytree(start(kinds, s))[0], panel, jnp.asarray(use, float)
        )
        for s in seeds
    ]
    x, least = min(found, key=lambda f: f[1])
    return by_name(jnp.asarray(x)), -least


def spread(q, panel, use=None):
    """Many kinds: a chain for each cell of a grid, and only the share of each is fitted.

    What a look sees is taken from `q`. The shares are found by turns: how well each kind
    explains each source that `use` marks, and how many like it the looks would have missed.
    """
    o = CONFIG["grid"]
    use = np.ones(len(panel.days), bool) if use is None else use
    duty, hours = (
        a.ravel() for a in np.meshgrid(o["duty"], o["memory"], indexing="ij")
    )
    q = q | dict(
        duty=jnp.asarray(np.log(duty / (1 - duty))),
        pace=jnp.asarray(np.log(24 / hours)),
    )
    given, never = (np.asarray(v)[:, use] for v in by_kind(q, told(q, panel)))
    fits, never = np.exp(given - given.max(0)), np.exp(never)
    share = np.full(len(duty), 1 / len(duty))
    for _ in range(o["turns"]):
        part = share[:, None] * fits
        # behind each source of the table stand those of the same looks that were never seen
        missed = share[:, None] * never / (1 - share @ never)
        share = (part / part.sum(0) + missed).sum(1) + o["extra"]
        share /= share.sum()
    return q | dict(kinds=jnp.asarray(np.log(share[:-1] / share[-1])))


def forecasts(q, panel):
    """At every look, from the looks before it alone.

    Returns:
        The chance that it sees the source, the chance that the source is on, and the
        chance of each kind. At the first look of a source that's its share of all sources.
    """
    looks = told(q, panel)

    def one(days, given, empty, real):
        def kind(source):
            first = source.stationary_state_probs()
            _, after = filtered(source, days, given, real)
            moved = jax.vmap(lambda p, gap: p @ source.transition_matrix(gap))(
                after[:-1], jnp.diff(days)
            )
            before = jnp.concatenate([first[None], moved])
            gives = jnp.where(real, jnp.log((before * given).sum(-1)), 0.0)
            return gives, 1 - (before * empty).sum(-1), 1 - before[:, 0]

        gives, sees, on = jax.vmap(kind)(sources_of(q))
        so_far = jnp.cumsum(gives, 1) - gives
        of_kind = jax.nn.softmax(log_shares(q)[:, None] + so_far, 0)
        return (of_kind * sees).sum(0), (of_kind * on).sum(0), of_kind.T

    return jax.vmap(one)(looks.days, looks.given, looks.empty, looks.real)


def made(q, panel, rng):
    """Looks at made sources, at the times and in the winds of the real ones.

    Each source is drawn again, kind and all, until it's seen at least once, since the
    others would not be in the table.

    Returns:
        The panel, and the kind of each source.
    """
    pace, on = np.exp(np.asarray(q["pace"])), np.asarray(jax.nn.sigmoid(q["duty"]))
    weights = np.asarray(jax.nn.softmax(jnp.append(q["levels"], 0.0)))
    levels = np.log(np.asarray(LEVELS))
    blur, read, half, power = (float(q[k]) for k in ("blur", "read", "half", "power"))
    blur, read = np.exp(blur), np.exp(read)
    lines = half + power * np.asarray(panel.log_wind)
    top = float(jax.nn.sigmoid(q["ceiling"]))
    S, K = panel.days.shape
    of_all = np.exp(np.asarray(log_shares(q)))
    kind = np.zeros(S, int)
    seen, logs = np.zeros((S, K), bool), np.full((S, K), np.nan)
    left = np.arange(S)
    while len(left):
        kind[left] = rng.choice(len(pace), len(left), p=of_all / of_all.sum())
        n, a, share = len(left), pace[kind[left]], on[kind[left]]
        is_on = rng.random(n) < share
        level = rng.choice(len(levels), n, p=weights)
        for k in range(int(panel.real[left].sum(1).max())):
            if k:
                gap = panel.days[left, k] - panel.days[left, k - 1]
                gap = np.where(panel.real[left, k], gap, 0.0)
                # a spell that never stopped keeps its level, and a new one draws again
                kept = is_on & (rng.random(n) < np.exp(-a * (1 - share) * gap))
                forget = np.exp(-a * gap)
                chance = share + (is_on - share) * forget  # to be on now
                stay = np.exp(-a * (1 - share) * gap)
                # where no time has passed, `kept` is always true and this isn't used
                stopped = np.where(gap > 0, 1 - stay, 1.0)
                again = np.where(is_on, (chance - stay) / stopped, chance)
                back = ~kept & (rng.random(n) < again)
                fresh = rng.choice(len(levels), n, p=weights)
                level = np.where(kept, level, fresh)
                is_on = kept | back
            m = levels[level] + read * rng.normal(size=n)
            chance = top * special.ndtr((m - lines[left, k]) / blur)
            hit = is_on & (rng.random(n) < chance) & panel.real[left, k]
            seen[left, k], logs[left, k] = hit, np.where(hit, m, np.nan)
        left = left[~seen[left].any(1)]
    return panel._replace(seen=seen, log_rate=logs), kind


def looked_again(panel, edges):
    """How often a look sees a source, by the time since the look before and what that saw.

    Returns:
        The number of looks and the share that saw the source, each (before, gap): first
        after an empty look, then after a sighting. And how much two readings that follow
        one another differ: half the mean square of the logarithm of their ratio.
    """
    gap = np.diff(panel.days, axis=1) * 24
    real = panel.real[:, 1:]
    group = np.searchsorted(edges, gap)
    was, now = panel.seen[:, :-1], panel.seen[:, 1:]
    apart = 0.5 * np.diff(panel.log_rate, axis=1) ** 2
    count, share, half = np.empty((3, 2, len(edges) + 1))
    for g in range(len(edges) + 1):
        for b in (0, 1):
            mine = real & (group == g) & (was == b)
            count[b, g], share[b, g] = mine.sum(), now[mine].mean()
            half[b, g] = np.nanmean(apart[mine]) if b else np.nan
    return count, share, half[1]
