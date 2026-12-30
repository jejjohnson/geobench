"""Four rates for the quakes of Central Italy, their clocks, and four checks of what a clock shows.

A clock is the compensator Λ(t): how many quakes the rate expects until t. If the rate is right, the quakes come at a constant rate of one on it.
"""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from quakes import CONFIG as RECORD, DAYS, KERNELS, one_each, table_of_quakes
from scipy import stats
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
MODELS = ("constant", "exponential", "power", "sizes")
CHECKS = ("gaps", "order", "neighbours", "size")
POWER = KERNELS["power"]


def quakes_with_sizes():
    """The times in days, and the magnitudes above the smallest one. Of a quake that was counted twice, the first time and the larger size."""
    table = table_of_quakes()
    table = table[table.mw >= RECORD["magnitude"]]
    times = one_each(table.day)
    which = np.searchsorted(times, table.day, side="right") - 1
    sizes = np.full(len(times), -np.inf)
    np.maximum.at(sizes, which, table.mw.to_numpy())
    return times, sizes - RECORD["magnitude"]


def split(kernel, p, sizes):
    """The background, the children of each quake, and the numbers of the kernel."""
    if kernel == "sizes":
        return p[0], p[1] * jnp.exp(p[4] * sizes), p[2:4], POWER
    return p[0], jnp.full(len(sizes), p[1]), p[2:], KERNELS[kernel]


def pair_sum(law, when, times, weight):
    """Σ weight · law(t − t_k) over the quakes before each time."""
    gap = when[:, None] - times[None]
    past = gap > 0
    return jnp.where(past, law(jnp.where(past, gap, 1.0)), 0.0) @ weight


def clock(kernel, p, when, times, sizes):
    """Λ(t), the quakes expected from time 0 until each time of `when`. With NumPy: every made record has another length, and JAX would compile for each."""
    if kernel == "constant":
        return p[0] * when
    base, children, numbers, law = split(kernel, p, sizes)
    gap = when[:, None] - times[None]
    come = law.before(np.maximum(gap, 0.0), numbers, np)
    return base * when + come @ np.asarray(children)


def fading(times, w):
    """Σ e^(−(t_k − t_j)/w) over the quakes before each one: Ozaki's recursion."""

    def quake(left, fade):
        left = fade * left
        return left + 1, left

    return jax.lax.scan(quake, 0.0, jnp.exp(-jnp.diff(times, prepend=times[0]) / w))[1]


def log_likelihood(kernel, p, times, sizes, mask, end):
    """Σ log λ(t_k) − Λ(end), over the quakes that `mask` keeps. The others stand at the end."""
    base, children, numbers, law = split(kernel, p, sizes)
    children = jnp.where(mask, children, 0.0)
    if kernel == "exponential":
        rate = base + p[1] / p[2] * fading(times, p[2])
    else:
        density = lambda s: law.density(s, numbers)
        rate = base + pair_sum(density, times, times, children)
    left = jnp.where(mask, end - times, 1.0)
    expected = base * end + (children * law.before(left, numbers, jnp)).sum()
    return jnp.where(mask, jnp.log(rate), 0.0).sum() - expected


def to_numbers(q):
    """The background, the children, the kernel's numbers and the slope in the magnitude, from the numbers that are searched: logarithms, but for the slope."""
    return jnp.where(jnp.arange(len(q)) < 4, jnp.exp(q), q)


def _loss(q, kernel, times, sizes, mask, end, middle, width):
    prior = 0.5 * (((q - middle) / width) ** 2).sum()
    return prior - log_likelihood(kernel, to_numbers(q), times, sizes, mask, end)


_slopes = jax.jit(jax.value_and_grad(_loss), static_argnums=1)


def fitted(kernel, times, sizes, end):
    """The most likely numbers, with weak priors: those of 16.1 and 16.2, and with the sizes that of 17.5."""
    if kernel == "constant":
        return np.array([len(times) / end])
    middle, width = CONFIG["sizes"]["middle"], CONFIG["sizes"]["width"]
    if kernel != "sizes":
        middle, width = np.log(RECORD["start_at"][kernel]), RECORD["reach"]
    middle = np.array(middle)
    # records are filled up to a multiple of this, so that one compiled function does for many
    room = -(-max(len(times), 1) // CONFIG["places"]) * CONFIG["places"]
    rest = (0, room - len(times))
    data = (
        np.pad(times, rest, constant_values=end),
        np.pad(sizes, rest),
        np.arange(room) < len(times),
        float(end),
        middle,
        np.array(width, float),
    )
    found = minimize(
        lambda q: [np.asarray(v) for v in _slopes(q, kernel, *data)], middle, jac=True
    )
    return np.asarray(to_numbers(found.x))


def make(kernel, p, end, rng, size):
    """Made quakes until `end`, family by family. `size(n)` draws n magnitudes above the smallest. With more than one child for each quake a record can run away: then it's cut off once it has more than `most`."""
    p = np.asarray(p, float)
    born = rng.uniform(0, end, rng.poisson(p[0] * end))
    now = born, size(len(born))
    all_of = [now]
    total = len(born)
    while kernel != "constant" and len(now[0]) and total <= CONFIG["most"]:
        law = KERNELS["power" if kernel == "sizes" else kernel]
        slope = p[4] if kernel == "sizes" else 0.0
        come = law.before(end - now[0], p[2:4], np)
        n = rng.poisson(
            np.minimum(p[1] * np.exp(slope * now[1]) * come, CONFIG["most"])
        )
        u = np.repeat(come, n) * rng.random(n.sum())
        born = np.repeat(now[0], n) + law.delay(u, p[2:4])
        now = born, size(len(born))
        all_of.append(now)
        total += len(born)
    times, sizes = (np.concatenate(v) for v in zip(*all_of, strict=True))
    order = np.argsort(times)
    return times[order], sizes[order]


def rescaled(kernel, p, times, sizes, start, end):
    """The quakes from `start` to `end` on the clock of a rate, from 0 on, and what the clock shows at the end."""
    inside = (times >= start) & (times < end)
    marks = np.concatenate([[start], times[inside], [end]])
    shown = clock(kernel, p, marks, times, sizes)
    return shown[1:-1] - shown[0], float(shown[-1] - shown[0])


def checks(ticks, last, sizes):
    """Four numbers that are small if the quakes come at a constant rate of one on the clock.

    gaps: the largest distance between the gaps and the exponential law with mean 1 (Kolmogorov and Smirnov).
    order: the same distance between the places on the clock and an even spread, so it's how far the count runs ahead of the clock or behind it, as a share of all quakes.
    neighbours: the rank correlation of each gap with the next one.
    size: the rank correlation of each quake's size with the gap after it.
    """
    gaps = np.diff(ticks, prepend=0.0)
    pairs = sliding_window_view(gaps, 2)
    return dict(
        gaps=float(stats.kstest(gaps, "expon").statistic),
        order=float(stats.kstest(ticks / last, "uniform").statistic),
        neighbours=float(stats.spearmanr(*pairs.T).statistic),
        size=float(stats.spearmanr(sizes[:-1], gaps[1:]).statistic),
    )


def checked(kernel, p, times, sizes, start=0.0, end=DAYS):
    inside = (times >= start) & (times < end)
    return checks(*rescaled(kernel, p, times, sizes, start, end), sizes[inside])


def again(kernel, p, end, seed, sizes):
    """The checks of a record that does come from the rate: with the numbers it was made from, and with numbers that are fitted to it, as ours are fitted to the quakes."""
    rng = np.random.default_rng(seed)
    times, own = make(kernel, p, end, rng, lambda n: rng.choice(sizes, n))
    if not CONFIG["fewest"] <= len(times) <= CONFIG["most"]:
        return dict(events=len(times))
    refit = fitted(kernel, times, own, end)
    return dict(
        events=len(times),
        known=checked(kernel, p, times, own, 0.0, end),
        fitted=checked(kernel, refit, times, own, 0.0, end),
    )


def swinging(level, swing, end, rng):
    """Events whose rate goes up and down once in the record."""
    times = np.sort(rng.uniform(0, end, rng.poisson(level * (1 + swing) * end)))
    rate = 1 + swing * np.sin(2 * np.pi * times / end)
    return times[rng.random(len(times)) * (1 + swing) < rate]


def mistake(name, events, seed):
    """One record of a study: it's made with one rate, and another one is fitted to it. Then a second record is made from the fitted rate, so that nothing is wrong, and fitted again. The checks of both."""
    case, rng = CONFIG["mistakes"][name], np.random.default_rng([seed, events])
    size = lambda n: rng.exponential(CONFIG["size"], n)
    p = case["truth"]
    if case["made"] == "swing":
        end = events / p[0]
        times = swinging(p[0], p[1], end, rng)
        sizes = size(len(times))
    else:
        children = p[1] / (1 - p[4] * CONFIG["size"]) if len(p) > 4 else p[1]
        end = events * (1 - children) / p[0]
        times, sizes = make(case["made"], p, end, rng, size)
    out = dict(name=name, events=events, came=len(times))
    if not CONFIG["fewest"] <= len(times) <= CONFIG["most"]:
        return out
    q = fitted(case["fitted"], times, sizes, end)
    out["wrong"] = checked(case["fitted"], q, times, sizes, 0.0, end)
    times, sizes = make(case["fitted"], q, end, rng, size)
    if not CONFIG["fewest"] <= len(times) <= CONFIG["most"]:
        return out
    q = fitted(case["fitted"], times, sizes, end)
    out["right"] = checked(case["fitted"], q, times, sizes, 0.0, end)
    out["right_came"] = len(times)
    return out
