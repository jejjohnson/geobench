"""Runs of a small model: one step after another, and every step at once by Newton's
method, written in NumPy as the knowledge base's notation states them."""

from __future__ import annotations

import dataclasses

import numpy as np
from jaxtyping import Float

from geobench.worlds.referees.dynamical_systems import DynamicalSystem


@dataclasses.dataclass(frozen=True)
class Solved:
    """A run solved all at once.

    Args:
        path: x_1 … x_T: the last guess whose misfit was finite.
        updates: How many times every step was corrected.
        converged: Whether every step follows from the one before, to the tolerance.
    """

    path: Float[np.ndarray, "time state"]
    updates: int
    converged: bool


def runge_kutta_step(
    system: DynamicalSystem, state: Float[np.ndarray, "*batch state"], step: float
) -> Float[np.ndarray, "*batch state"]:
    """Φ(x) = x + (Δt / 6)(k₁ + 2k₂ + 2k₃ + k₄), the classical Runge–Kutta step."""
    k1 = system.tendency(state)
    k2 = system.tendency(state + 0.5 * step * k1)
    k3 = system.tendency(state + 0.5 * step * k2)
    k4 = system.tendency(state + step * k3)
    return state + step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def runge_kutta_jacobian(
    system: DynamicalSystem, state: Float[np.ndarray, "*batch state"], step: float
) -> Float[np.ndarray, "*batch state state"]:
    """∂Φ/∂x, by the chain rule through the four stages.

    K₁ = J(x), K₂ = J(x + ½Δt k₁)(I + ½Δt K₁), …;
    ∂Φ/∂x = I + (Δt / 6)(K₁ + 2K₂ + 2K₃ + K₄)
    """
    identity = np.eye(state.shape[-1])
    k1 = system.tendency(state)
    k2 = system.tendency(state + 0.5 * step * k1)
    k3 = system.tendency(state + 0.5 * step * k2)
    slope1 = system.jacobian(state)
    slope2 = system.jacobian(state + 0.5 * step * k1) @ (identity + 0.5 * step * slope1)
    slope3 = system.jacobian(state + 0.5 * step * k2) @ (identity + 0.5 * step * slope2)
    slope4 = system.jacobian(state + step * k3) @ (identity + step * slope3)
    return identity + step / 6.0 * (slope1 + 2.0 * slope2 + 2.0 * slope3 + slope4)


def step_through(
    system: DynamicalSystem,
    start: Float[np.ndarray, " state"],
    step: float,
    count: int,
) -> Float[np.ndarray, "time state"]:
    """x_t = Φ(x_{t−1}), t = 1 … T, one after another."""
    path = np.empty((count, start.size))
    state = start
    for index in range(count):
        state = runge_kutta_step(system, state, step)
        path[index] = state
    return path


def coarse_guess(
    system: DynamicalSystem,
    start: Float[np.ndarray, " state"],
    step: float,
    count: int,
    stride: int,
) -> Float[np.ndarray, "time state"]:
    """A run at ``stride`` times the step, with straight lines between its states."""
    coarse = step_through(system, start, stride * step, count // stride)
    coarse = np.vstack([start, coarse])
    known = stride * np.arange(coarse.shape[0])
    wanted = np.arange(1, count + 1)
    return np.stack([np.interp(wanted, known, column) for column in coarse.T], axis=1)


def parallel_newton(
    system: DynamicalSystem,
    start: Float[np.ndarray, " state"],
    step: float,
    guess: Float[np.ndarray, "time state"],
    *,
    tolerance: float,
    most_updates: int,
) -> Solved:
    """Correct every step of a run at once until each follows from the one before.

    c_t = Φ(x̂_{t−1}) − x̂_t, F_t = ∂Φ/∂x (x̂_{t−1});
    δ_t = F_t δ_{t−1} + c_t from δ_0 = 0;  x̂_t ← x̂_t + δ_t, until max_t |c_t| < tol

    The recursion for δ is run in order here; run as an associative scan it is what
    spreads the work over time, and gives the same numbers.

    Args:
        system: The system.
        start: x_0.
        step: Δt.
        guess: x̂_1 … x̂_T to start from.
        tolerance: tol, on the largest misfit.
        most_updates: Give up after this many corrections.

    Returns:
        The path, how many corrections it took and whether it converged.

    Examples:
        >>> decay = DynamicalSystem(lambda x: -x, lambda x: -np.ones((*x.shape, 1)))
        >>> guess = np.ones((10, 1))
        >>> solved = parallel_newton(
        ...     decay, np.ones(1), 0.1, guess, tolerance=1e-12, most_updates=5
        ... )
        >>> solved.updates, solved.converged
        (1, True)
    """
    path = guess
    for update in range(most_updates + 1):
        before = np.vstack([start, path[:-1]])
        misfit = runge_kutta_step(system, before, step) - path
        if np.max(np.abs(misfit)) < tolerance:
            return Solved(path, update, converged=True)
        if update == most_updates:
            break
        jacobians = runge_kutta_jacobian(system, before, step)
        corrections = np.empty_like(path)
        correction = np.zeros(start.size)
        # where errors grow the corrections can overflow, which is caught below
        with np.errstate(over="ignore", invalid="ignore"):
            for index in range(path.shape[0]):
                correction = jacobians[index] @ correction + misfit[index]
                corrections[index] = correction
        ahead = path + corrections
        # the next misfit needs four products of the state: past this it overflows
        if not np.all(np.abs(ahead) < 1e50):
            return Solved(path, update + 1, converged=False)
        path = ahead
    return Solved(path, most_updates, converged=False)
