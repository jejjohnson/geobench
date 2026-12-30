"""Water that a hurricane pushes against the coast of Texas and Louisiana, on a grid of any cell size.

The depth-averaged equations without the advection of momentum, on an Arakawa C grid, forward in the level η and
backward in the two transports. The wind is Holland's profile (1980) around a storm that moves on a straight line. The
coast is a wall: no land is flooded, and there is no tide and no wave set-up.
"""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import netcdf_file
from scipy.ndimage import label, map_coordinates

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
G, WATER, AIR, CORIOLIS = (
    9.81,
    1025.0,
    1.15,
    2 * 7.2921e-5 * np.sin(np.radians(CONFIG["middle"])),
)
KM = 111.195  # in a degree of latitude


def plane(lon, lat):
    """Degrees to km from the southwest corner of the box."""
    west, south = CONFIG["corner"]
    return (np.asarray(lon) - west) * KM * np.cos(np.radians(CONFIG["middle"])), (
        np.asarray(lat) - south
    ) * KM


def along(km):
    """The place so many km along the coast, from the southwest: (x, y) in km."""
    x, y = plane(*np.array(CONFIG["coast"]).T)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    return np.interp(km, s, x), np.interp(km, s, y)


def coast_length():
    return float(
        np.hypot(*np.diff(np.array(plane(*np.array(CONFIG["coast"]).T)))).sum()
    )


def depths(cell):
    """The depth of each cell [m], (north, east), 0 on land. A cell is water if half of it is; lakes are left out."""
    with netcdf_file(HERE / "data/etopo.nc", mmap=False) as file:
        height, lat, lon = (
            np.array(file.variables[k][:], float)
            for k in ("altitude", "latitude", "longitude")
        )
    wide, high = CONFIG["size"]
    x, y = np.arange(0.5, wide), np.arange(0.5, high)  # every km
    west, south = CONFIG["corner"]
    columns = (west + x / KM / np.cos(np.radians(CONFIG["middle"])) - lon[0]) / (
        lon[1] - lon[0]
    )
    rows = (south + y / KM - lat[0]) / (lat[1] - lat[0])
    fine = map_coordinates(height, np.meshgrid(rows, columns, indexing="ij"), order=1)
    blocks = (
        fine.reshape(high // cell, cell, wide // cell, cell)
        .swapaxes(1, 2)
        .reshape(high // cell, wide // cell, -1)
    )
    wet = blocks < 0
    depth = np.where(wet, -blocks, 0).sum(-1) / np.maximum(wet.sum(-1), 1)
    pieces, _ = label(wet.mean(-1) >= 0.5)
    ocean = pieces == np.bincount(pieces[pieces > 0]).argmax()
    return np.where(ocean, np.maximum(depth, CONFIG["least_depth"]), 0.0)


def coast_cells(depth, cell):
    """The water cell nearest to each point of the coast, as row and column."""
    x, y = along(
        (np.arange(CONFIG["points"]) + 0.5) * coast_length() / CONFIG["points"]
    )
    row, column = np.nonzero(depth > 0)
    near = (
        (x[:, None] - (column + 0.5) * cell) ** 2
        + (y[:, None] - (row + 0.5) * cell) ** 2
    ).argmin(1)
    return row[near], column[near]


def weather(storm, hour, x, y):
    """Stress of the wind east and north [N/m²], and the pressure below normal [Pa], at (x, y) in km."""
    x0, y0, drop, radius, speed = storm  # km, km, hPa, km, m/s
    heading = jnp.radians(CONFIG["heading"])
    go = speed * jnp.array([jnp.sin(heading), jnp.cos(heading)])
    dx, dy = x - x0 - go[0] * hour * 3.6, y - y0 - go[1] * hour * 3.6
    r = jnp.sqrt(dx**2 + dy**2 + 1.0)
    ratio = (radius / r) ** CONFIG["shape"]
    pressure = 100 * drop * (1 - jnp.exp(-ratio))
    turn = 500 * r * CORIOLIS
    wind = CONFIG["surface"] * (
        jnp.sqrt(CONFIG["shape"] * 100 * drop / AIR * ratio * jnp.exp(-ratio) + turn**2)
        - turn
    )
    inflow = jnp.radians(CONFIG["inflow"])
    c, s = jnp.cos(inflow), jnp.sin(inflow)
    share = CONFIG["carried"] * wind / (wind.max() + 1e-3)
    east = wind * (-dy * c - dx * s) / r + share * go[0]
    north = wind * (dx * c - dy * s) / r + share * go[1]
    strength = jnp.sqrt(east**2 + north**2)
    drag = jnp.minimum(
        CONFIG["wind_drag"]["still"] + CONFIG["wind_drag"]["slope"] * strength,
        CONFIG["wind_drag"]["most"],
    )
    return AIR * drag * strength * east, AIR * drag * strength * north, pressure


def times(cell):
    """Step of the clock [s] and the number of steps."""
    step = CONFIG["courant"] * 1000 * cell / np.sqrt(2 * G * depths(cell).max())
    first, last = CONFIG["hours"]
    count = int(np.ceil((last - first) * 3600 / step))
    return (last - first) * 3600 / count, count


@partial(jax.jit, static_argnums=(2, 3, 4))
def _run(storm, depth, cell, count, every):
    dt, m = (CONFIG["hours"][1] - CONFIG["hours"][0]) * 3600 / count, 1000.0 * cell
    wet = depth > 0
    rows, columns = depth.shape
    x, y = jnp.meshgrid(
        (jnp.arange(columns) + 0.5) * cell, (jnp.arange(rows) + 0.5) * cell
    )
    doors = [wet[:, 1:] & wet[:, :-1], wet[1:] & wet[:-1]]
    edge = wet & (
        (y < cell) | (x > (columns - 1) * cell)
    )  # the open sea, south and east

    def one(state, k):
        level, u, v, most = state
        hour = CONFIG["hours"][0] + k * dt / 3600
        east, north, low = weather(storm, hour, x, y)
        head = level - low / (WATER * G)
        thick = jnp.maximum(depth + level, CONFIG["least_water"])
        hu, hv = (thick[:, 1:] + thick[:, :-1]) / 2, (thick[1:] + thick[:-1]) / 2
        # the other velocity, at the doors of this one
        V = jnp.pad(v, ((1, 1), (0, 0)))
        U = jnp.pad(u, ((0, 0), (1, 1)))
        v_there = (V[:-1, 1:] + V[1:, 1:] + V[:-1, :-1] + V[1:, :-1]) / 4
        u_there = (U[1:, :-1] + U[1:, 1:] + U[:-1, :-1] + U[:-1, 1:]) / 4
        rub = lambda a, b, h: 1 + dt * CONFIG["bottom_drag"] * jnp.sqrt(a**2 + b**2) / h
        u_next = (
            u
            + dt
            * (
                CORIOLIS * v_there
                - G * (head[:, 1:] - head[:, :-1]) / m
                + (east[:, 1:] + east[:, :-1]) / (2 * WATER * hu)
            )
        ) / rub(u, v_there, hu)
        v_next = (
            v
            + dt
            * (
                -CORIOLIS * u_there
                - G * (head[1:] - head[:-1]) / m
                + (north[1:] + north[:-1]) / (2 * WATER * hv)
            )
        ) / rub(v, u_there, hv)
        u, v = u_next * doors[0], v_next * doors[1]
        flow = jnp.pad(hu * u, ((0, 0), (1, 1))), jnp.pad(hv * v, ((1, 1), (0, 0)))
        level = (
            level
            - dt * (flow[0][:, 1:] - flow[0][:, :-1] + flow[1][1:] - flow[1][:-1]) / m
        )
        level = jnp.where(edge, low / (WATER * G), level) * wet
        return (level, u, v, jnp.maximum(most, level)), None

    def stretch(state, start):
        state, _ = jax.lax.scan(one, state, start + jnp.arange(every))
        return state, state[0]

    zero = jnp.zeros(depth.shape)
    state = (zero, zero[:, 1:], zero[1:], zero - 9.0)
    state, film = jax.lax.scan(stretch, state, jnp.arange(0, count, every))
    return state[3], film


def simulate(storm, cell, frames=1):
    """The highest level of each cell [m] in one storm, (north, east), and the level at `frames` even times.

    The storm is (landfall [km along the coast], drop of the pressure [hPa], radius [km], speed [m/s]).
    """
    _, count = times(cell)
    every = -(-count // frames)
    x, y = along(storm[0])
    most, film = _run(
        jnp.array([x, y, *storm[1:]], jnp.float32),
        jnp.asarray(depths(cell), jnp.float32),
        cell,
        every * frames,
        every,
    )
    return np.asarray(most), np.asarray(film)
