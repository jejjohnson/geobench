"""The model of chapter 32 as a straight line, forwards and backwards.

Two things are changed. The slopes inside a box have no limit any more, so twice the gas
gives exactly twice the answer (Fromm's scheme). And the mixing near the ground gets its
own backward rule: it's a symmetric solve, so going back is the same solve again.
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp


REPORTS = Path(__file__).resolve().parents[1]
sys.path.append(str(REPORTS / "ftm-around-the-planet"))  # the model of chapter 32

import air
import burn
import planet


def slope(x, axis):
    """The slope in each box, without a limit."""
    return (jnp.roll(x, -1, axis) - jnp.roll(x, 1, axis)) / 2


_stir = air.stir


@jax.custom_vjp
def stir(x, mass, blend):
    """To and fro between neighbours: (m + L) x' = m x, with L symmetric."""
    return _stir(x, mass, blend)


def _there(x, mass, blend):
    return _stir(x, mass, blend), (mass, blend)


def _back(kept, y):
    mass, blend = kept
    return mass * _stir(y / mass, mass, blend), None, None


stir.defvjp(_there, _back)
air.slope, air.stir = slope, stir  # `air.step` looks them up when it's compiled


@jax.jit
def forward(x, today, more, loss):
    """A day of many gases, as `air.carry`."""
    return air.carry(x, today, more, loss)


@jax.jit
def backward(end, mean, today, loss):
    """The same day backwards, for a scalar whose slopes with the gas at the end of the
    day and with its mean over the day are `end` and `mean`. Gives the slopes with the
    gas at the start of the day, and with what comes in   [per x kg/s]."""
    zero = jnp.zeros_like(end)
    day = lambda x, more: air.carry(x, today, more, loss)
    return jax.vjp(day, zero, zero)[1]((end, mean))


__all__ = ["air", "backward", "burn", "forward", "planet"]
