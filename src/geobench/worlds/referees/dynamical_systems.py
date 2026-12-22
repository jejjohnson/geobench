"""Small dynamical systems with their Jacobians, and their trajectories to round-off:
the truth a time-stepping scheme is held against."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
from jaxtyping import Float
from scipy.integrate import solve_ivp


@dataclasses.dataclass(frozen=True)
class DynamicalSystem:
    """dx/dt = f(x), with f and ∂f/∂x taking states along the last axis."""

    tendency: Callable[[Float[np.ndarray, "*batch state"]], np.ndarray]
    jacobian: Callable[[Float[np.ndarray, "*batch state"]], np.ndarray]


def _stack(rows: list[list], shape: tuple[int, ...]) -> np.ndarray:
    # a matrix per state from its elements, some of them constants
    return np.stack(
        [np.stack([np.broadcast_to(e, shape) for e in row], axis=-1) for row in rows],
        axis=-2,
    )


def _convection(state: np.ndarray) -> np.ndarray:
    # Lorenz (1963): σ = 10, ρ = 28, β = 8/3
    x, y, z = np.moveaxis(state, -1, 0)
    return np.stack(
        [10.0 * (y - x), x * (28.0 - z) - y, x * y - 8.0 / 3.0 * z], axis=-1
    )


def _convection_jacobian(state: np.ndarray) -> np.ndarray:
    x, y, z = np.moveaxis(state, -1, 0)
    rows = [[-10.0, 10.0, 0.0], [28.0 - z, -1.0, -x], [y, x, -8.0 / 3.0]]
    return _stack(rows, x.shape)


def _oscillator(state: np.ndarray) -> np.ndarray:
    # van der Pol: x″ = (1 − x²) x′ − x, whose trajectories close in on one cycle
    x, y = np.moveaxis(state, -1, 0)
    return np.stack([y, (1.0 - x**2) * y - x], axis=-1)


def _oscillator_jacobian(state: np.ndarray) -> np.ndarray:
    x, y = np.moveaxis(state, -1, 0)
    return _stack([[0.0, 1.0], [-2.0 * x * y - 1.0, 1.0 - x**2]], x.shape)


# The system of each name a scenario may use.
SYSTEMS = {
    "lorenz_convection": DynamicalSystem(_convection, _convection_jacobian),
    "van_der_pol": DynamicalSystem(_oscillator, _oscillator_jacobian),
}


def end_state(
    system: DynamicalSystem, start: Float[np.ndarray, " state"], length: float
) -> Float[np.ndarray, " state"]:
    """x(T) from x(0), by an eighth-order scheme with its step set by the error.

    Args:
        system: The system.
        start: x(0).
        length: T, in the system's own time units.

    Returns:
        x(T).

    Examples:
        >>> decay = DynamicalSystem(lambda x: -x, lambda x: -np.eye(1))
        >>> bool(np.isclose(end_state(decay, np.ones(1), 1.0)[0], np.exp(-1.0)))
        True
    """
    solved = solve_ivp(
        lambda _, state: system.tendency(state),
        (0.0, length),
        start,
        method="DOP853",
        rtol=1e-13,
        atol=1e-13,
    )
    return solved.y[:, -1]
