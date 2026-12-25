"""A thing that switches on and off at random, looked at now and then."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from jaxtyping import Float

from geobench.kb.backends.numpy.search import least_in_logs


Waits = Float[np.ndarray, " sample"]


def on_off_curve(weights: Float[np.ndarray, " param"], waits: Waits) -> Waits:
    """P(r) = p [π + (1 − π) exp(−r / T)], the chance of a sighting r after another.

    Args:
        weights: β = (p, π, T): the chance of a sighting while it is on, the share of
            the time it is on, and its memory, in the units of the waits.
        waits: r, the time since a sighting.

    Examples:
        >>> on_off_curve(np.array([0.8, 0.5, 2.0]), np.array([0.0, 1e9])).tolist()
        [0.8, 0.4]
    """
    seen, share, memory = weights
    return seen * (share + (1.0 - share) * np.exp(-waits / memory))


def two_state_markov_chain(
    outcome: Waits,
    waits: Waits,
    starts: Sequence[Sequence[float]],
    limits: Sequence[tuple[float, float]],
    misses: bool = True,
) -> Float[np.ndarray, " param"]:
    """β̂ = argmax_β Σ_i [d_i log P(r_i) + (1 − d_i) log(1 − P(r_i))], P of on_off_curve.

    The knowledge base states the search as Fisher scoring. Here it is L-BFGS-B between
    limits, since the most likely share or chance can sit at 1, and from several starts,
    since a memory far from the waits leaves nothing to climb.

    Args:
        outcome: d, 1 where it was seen again.
        waits: r, the time since the sighting before, positive.
        starts: Where each search for (p, π, T) starts.
        limits: The lowest and the highest p, π and T looked for. Those of p and π lie
            inside (0, 1), where the logarithms are finite.
        misses: Whether p is fitted. If not, p = 1: it is seen whenever it is on.

    Returns:
        β̂ = (p, π, T).

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> r = rng.uniform(0.1, 30.0, 40000)
        >>> chance = on_off_curve(np.array([0.8, 0.5, 5.0]), r)
        >>> d = (rng.random(40000) < chance).astype(float)
        >>> starts = [(0.9, 0.3, 1.0), (0.9, 0.3, 10.0)]
        >>> limits = [(0.01, 0.99), (0.01, 0.99), (0.1, 100.0)]
        >>> found = two_state_markov_chain(d, r, starts, limits)
        >>> bool(np.allclose(found, [0.8, 0.5, 5.0], rtol=0.1))
        True
    """

    def cost(free: Float[np.ndarray, " free"]) -> float:
        weights = free if misses else np.array([1.0, *free])
        chance = on_off_curve(weights, waits)
        # the mean of −log P where it was seen, and of −log(1 − P) where it was not
        return -float(np.mean(np.log(np.where(outcome == 1.0, chance, 1.0 - chance))))

    # without misses only π and T are searched for
    first = 0 if misses else 1
    searches = [
        [(at, *limit) for at, limit in zip(start, limits, strict=True)][first:]
        for start in starts
    ]
    found = [least_in_logs(cost, search) for search in searches]
    best = min(found, key=cost)
    return best if misses else np.array([1.0, *best])
