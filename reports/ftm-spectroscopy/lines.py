"""Lines of HITRAN and what heat and pressure do to them, in JAX.

The laws are HITRAN's own (Gordon et al. 2022; Korkin et al. 2025, eqs. 1 to 18). Each takes plain numbers and arrays, so a gradient can go back to every one of them.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import wofz


jax.config.update("jax_enable_x64", True)

T_REF = 296.0  # K, of every number in HITRAN
C2 = 1.4387768775  # cm K: h c / k_B
LIGHT = 299792458.0  # m/s
GAS = 8.31446261815324  # J/mol/K
WING = 25.0  # cm-1: a line ends here, as the continuum of water assumes
ISOTOPOLOGUES = "1234567890AB"

# name, first and last character of the 160 of a record, and how to read it
FIELDS = (
    ("molecule", 0, 2, int),
    ("isotopologue", 2, 3, lambda c: ISOTOPOLOGUES.index(c) + 1),
    ("nu", 3, 15, float),  # cm-1
    ("strength", 15, 25, float),  # cm-1/(molecule cm-2), at 296 K
    ("gamma_air", 35, 40, float),  # cm-1/atm, half the width at half the height
    ("gamma_self", 40, 45, float),
    ("e_lower", 45, 55, float),  # cm-1
    ("n_air", 55, 59, float),
    ("delta_air", 59, 67, float),  # cm-1/atm
)
CODES = ("nu", "strength", "gamma_air", "gamma_self", "n_air", "delta_air")


class Lines(NamedTuple):
    """The numbers of N lines, all of one gas."""

    nu: jax.Array
    strength: jax.Array
    gamma_air: jax.Array
    gamma_self: jax.Array
    e_lower: jax.Array
    n_air: jax.Array
    delta_air: jax.Array
    isotopologue: jax.Array  # from 1, the most common one


def read_records(path, low=-np.inf, high=np.inf):
    """The records of a HITRAN file between two wavenumbers, as columns; the codes of the uncertainty as `code_<name>`."""
    rows = [r.rstrip("\n") for r in open(path) if r.strip()]
    rows = [r for r in rows if low <= float(r[3:15]) <= high]
    table = {
        name: np.array([read(r[a:b].strip() or "0") for r in rows])
        for name, a, b, read in FIELDS
    }
    for k, name in enumerate(CODES):
        table[f"code_{name}"] = np.array([int(r[127 + k].strip() or 0) for r in rows])
    return table


def as_lines(table):
    """The part of the records that the laws below read."""
    return Lines(**{name: jnp.asarray(table[name]) for name in Lines._fields})


def strength(lines, t, q_ratio):
    """S(T) of each line; `q_ratio` is Q(296 K) / Q(T) of its isotopologue."""
    boltzmann = jnp.exp(-C2 * lines.e_lower * (1 / t - 1 / T_REF))
    emitted = jnp.expm1(-C2 * lines.nu / t) / jnp.expm1(-C2 * lines.nu / T_REF)
    return lines.strength * q_ratio * boltzmann * emitted


def pressure_width(lines, t, p, own=0.0):
    """Half the width at half the height from collisions, cm-1; `own` is the share of the gas in the air."""
    at_296 = lines.gamma_air * (1 - own) + lines.gamma_self * own
    return at_296 * p * (T_REF / t) ** lines.n_air


def speed_width(nu, t, mass):
    """The standard deviation of the bell that the speed of the molecules makes, cm-1; `mass` in g/mol."""
    return nu / LIGHT * jnp.sqrt(GAS * t / (mass * 1e-3))


def voigt(offset, sigma, gamma):
    """The shape of a line, with area one: a bell of width `sigma` smeared by collisions of width `gamma`."""
    scale = sigma * jnp.sqrt(2.0)
    return jnp.real(wofz((offset + 1j * gamma) / scale)) / (scale * jnp.sqrt(jnp.pi))


def cross_section(nu, lines, t, p, mass, q_ratio, own=0.0, wing=WING, chunk=256):
    """The sum of the lines at each `nu`, cm2/molecule. `mass` and `q_ratio` have a value for each line."""
    s = strength(lines, t, q_ratio)
    gamma = pressure_width(lines, t, p, own)
    centre = lines.nu + lines.delta_air * p * (1 - own)
    sigma = speed_width(centre, t, mass)

    def one(line):
        at, s, sigma, gamma = line
        offset = nu - at
        near = jnp.abs(offset) <= wing
        return jnp.where(near, s * voigt(offset, sigma, gamma), 0.0)

    @jax.checkpoint
    def add(total, lines):
        return total + jax.vmap(one)(lines).sum(0), None

    size = lines.nu.shape[0]
    whole = size - size % chunk
    columns = (centre, s, sigma, gamma)
    total = jnp.zeros_like(nu)
    if whole:
        packs = [c[:whole].reshape(-1, chunk) for c in columns]
        total, _ = jax.lax.scan(add, total, tuple(packs))
    if whole < size:
        total, _ = add(total, tuple(c[whole:] for c in columns))
    return total
