"""Small models made of stocks and flows, whatever the stocks hold.

A flow takes from one stock what it puts into another, so nothing is lost by accident:
people who fall ill leave the healthy ones, and a drug that reaches the blood leaves the
gut. A model is a list of flows, and `run`, `fit` and `belief_from` never ask what it is
a model of. ``reports/two-small-systems`` runs an epidemic and a drug on them.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from jaxtyping import Float
from scipy.optimize import least_squares

from geobench.kb.backends.numpy.stepping import runge_kutta_step
from geobench.worlds.referees.dynamical_systems import DynamicalSystem


Stocks = Mapping[str, np.ndarray]
Settings = Mapping[str, np.ndarray]
Rate = Callable[[Stocks, Settings], np.ndarray]
Parameters = Float[np.ndarray, " parameter"]


@dataclasses.dataclass(frozen=True)
class Flow:
    """An amount that moves from one stock to another.

    Args:
        source: The stock it leaves, or None when it comes from outside.
        target: The stock it enters, or None when it leaves the system.
        rate: How much moves per unit of time, from the stocks and the settings.
    """

    source: str | None
    target: str | None
    rate: Rate


def first_order(stock: str, constant: str) -> Rate:
    """k x: a fixed share of a stock moves per unit of time.

    Examples:
        >>> float(first_order("gut", "k")({"gut": np.array(4.0)}, {"k": 0.5}))
        2.0
    """
    return lambda stocks, settings: settings[constant] * stocks[stock]


def mass_action(first: str, second: str, constant: str) -> Rate:
    """k x y: two stocks meet, and each meeting moves the same amount.

    Examples:
        >>> rate = mass_action("well", "ill", "k")
        >>> float(rate({"well": np.array(0.5), "ill": np.array(0.1)}, {"k": 2.0}))
        0.1
    """
    return lambda stocks, settings: settings[constant] * stocks[first] * stocks[second]


def net_change(
    flows: Sequence[Flow], stocks: Stocks, settings: Settings
) -> dict[str, np.ndarray]:
    """dx/dt of every stock: what enters it minus what leaves it.

    Examples:
        >>> decay = Flow("gut", "blood", first_order("gut", "k"))
        >>> stocks = {"gut": np.array(4.0), "blood": np.array(0.0)}
        >>> change = net_change([decay], stocks, {"k": 0.5})
        >>> float(change["gut"]), float(change["blood"])
        (-2.0, 2.0)
    """
    change = {name: np.zeros_like(value) for name, value in stocks.items()}
    for flow in flows:
        amount = flow.rate(stocks, settings)
        if flow.source is not None:
            change[flow.source] = change[flow.source] - amount
        if flow.target is not None:
            change[flow.target] = change[flow.target] + amount
    return change


def _as_system(
    flows: Sequence[Flow], names: Sequence[str], settings: Settings
) -> DynamicalSystem:
    # the stocks as one state, along the last axis
    def tendency(state: np.ndarray) -> np.ndarray:
        stocks = {name: state[..., i] for i, name in enumerate(names)}
        change = net_change(flows, stocks, settings)
        return np.stack([change[name] for name in names], axis=-1)

    def jacobian(state: np.ndarray) -> np.ndarray:
        raise NotImplementedError("a model of flows is stepped, never linearised")

    return DynamicalSystem(tendency, jacobian)


def run(
    flows: Sequence[Flow],
    start: Stocks,
    settings: Settings,
    times: Sequence[float] | np.ndarray,
    step: float,
) -> dict[str, np.ndarray]:
    """The stocks at the times asked for, by the classical Runge–Kutta scheme.

    Args:
        flows: The model.
        start: Each stock at the first time. Arrays run many cases at once.
        settings: The numbers the rates read, of the shape of the stocks or one for all.
        times: When the stocks are wanted, rising. The first is the start.
        step: The longest time step.

    Returns:
        Each stock, with the times along its first axis.

    Raises:
        ValueError: If the times do not rise.

    Examples:
        >>> decay = [Flow("gut", None, first_order("gut", "k"))]
        >>> found = run(decay, {"gut": np.array(1.0)}, {"k": 1.0}, [0.0, 1.0], 0.05)
        >>> print(f"{found['gut'][-1]:.6f}")
        0.367879
    """
    gaps = np.diff(times)
    if np.any(gaps < 0):
        raise ValueError("the times have to rise")
    system = _as_system(flows, list(start), settings)
    values = [np.asarray(value, float) for value in start.values()]
    state = np.stack(np.broadcast_arrays(*values), axis=-1)
    kept = [state]
    for gap in gaps:
        count = max(math.ceil(gap / step - 1e-9), 1)
        for _ in range(count):
            state = runge_kutta_step(system, state, gap / count)
        kept.append(state)
    path = np.stack(kept)
    return {name: path[..., i] for i, name in enumerate(start)}


@dataclasses.dataclass(frozen=True)
class Belief:
    """What is thought of the parameters before a case is seen: 𝒩(mean, spread²)."""

    mean: Parameters
    spread: Parameters


def belief_from(fits: Sequence[Parameters] | np.ndarray) -> Belief:
    """The mean and the spread of the parameters that other cases turned out to have.

    Examples:
        >>> belief = belief_from([np.array([1.0]), np.array([3.0])])
        >>> float(belief.mean[0]), round(float(belief.spread[0]), 3)
        (2.0, 1.414)
    """
    table = np.asarray(fits)
    return Belief(table.mean(axis=0), table.std(axis=0, ddof=1))


def fit(
    answer: Callable[[np.ndarray], np.ndarray],
    seen: Float[np.ndarray, " reading"],
    noise: Float[np.ndarray, " reading"],
    belief: Belief,
    *,
    nudge: float = 1e-5,
) -> Parameters:
    """The parameters that balance the readings of one case against the belief.

    Minimises ∑ᵢ ((yᵢ − fᵢ(θ)) / σᵢ)² + ∑ⱼ ((θⱼ − mⱼ) / sⱼ)².

    Args:
        answer: What the model says of the readings: from parameters of shape
            (parameter, case) to readings of shape (reading, case).
        seen: The readings. With none, the belief comes back.
        noise: The error of each reading.
        belief: What the other cases say.
        nudge: The step of the slopes, in spreads of the belief.

    Examples:
        >>> belief = Belief(np.array([0.0]), np.array([1.0]))
        >>> found = fit(lambda theta: theta, np.array([2.0]), np.array([1.0]), belief)
        >>> round(float(found[0]), 6)
        1.0
    """
    if not len(seen):
        return belief.mean.copy()

    def off(scaled: np.ndarray) -> np.ndarray:
        # one column per case; the parameters are in spreads from the belief's mean
        theta = belief.mean[:, None] + belief.spread[:, None] * scaled
        misses = (answer(theta) - seen[:, None]) / noise[:, None]
        return np.concatenate([misses, scaled])

    def slopes(scaled: np.ndarray) -> np.ndarray:
        steps = nudge * np.eye(scaled.size)
        around = off(np.hstack([scaled[:, None] + steps, scaled[:, None] - steps]))
        up, down = np.split(around, 2, axis=1)
        return (up - down) / (2 * nudge)

    start = np.zeros(belief.mean.size)
    found = least_squares(lambda x: off(x[:, None])[:, 0], start, jac=slopes)
    return belief.mean + belief.spread * found.x
