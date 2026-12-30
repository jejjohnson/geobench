"""A tsunami on the open ocean: long waves on the sphere, on an Arakawa C grid, forward in the level and backward in the transports.

The equations are linear, since a wave of half a metre on 5 km of water is small. The coast is a wall, waves leave
through the edges of the box, and there is no friction. The sea surface starts as the uplift of the sea floor.
"""

from functools import lru_cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from fault import uplift
from scipy.io import netcdf_file

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
jax.config.update("jax_enable_x64", True)
G, EARTH, SPIN = 9.81, 6.371e6, 7.2921e-5


@lru_cache
def basin(box, cell=CONFIG["cell"]):
    """The middles of the cells, and their depth [m], (north, east), 0 on land. A cell is water if half of it is."""
    (south, north), (west, east), _ = CONFIG[box].values()
    with netcdf_file(HERE / "data/etopo.nc", mmap=False) as file:
        height, lat, lon = (
            np.array(file.variables[k][:], float)
            for k in ("altitude", "latitude", "longitude")
        )
    rows, columns = round((north - south) / cell), round((east - west) / cell)
    row, column = (
        np.floor((lat - south) / cell + 1e-6).astype(int),
        np.floor((lon - west) / cell + 1e-6).astype(int),
    )
    a, b = (row >= 0) & (row < rows), (column >= 0) & (column < columns)
    at = (row[a][:, None] * columns + column[b]).ravel()
    z = height[a][:, b].ravel()
    count, wet = (np.bincount(at, w, rows * columns) for w in (np.ones(len(z)), z < 0))
    depth = np.bincount(at, np.where(z < 0, -z, 0), rows * columns) / np.maximum(wet, 1)
    depth = np.where(
        wet >= count / 2, np.maximum(depth, CONFIG["least_depth"]), 0.0
    ).reshape(rows, columns)
    return (
        south + (np.arange(rows) + 0.5) * cell,
        west + (np.arange(columns) + 0.5) * cell,
        depth,
    )


@partial(jax.jit, static_argnums=(2, 3))
def _run(start, grid, every, frames):
    depth, dx, dy, dt, f, spots = grid
    wet = depth > 0
    hx = jnp.where(wet[:, 1:] & wet[:, :-1], (depth[:, 1:] + depth[:, :-1]) / 2, 0)
    hy = jnp.where(wet[1:] & wet[:-1], (depth[1:] + depth[:-1]) / 2, 0)
    wide, turn = (
        (dx[1:] + dx[:-1]) / 2,
        (f[1:] + f[:-1]) / 2,
    )  # at the doors to the north
    speed = jnp.sqrt(G * depth)

    def one(state, _):
        level, u, v = (
            state  # u and v are transports [m²/s], at the doors to the east and to the north
        )
        U, V = jnp.pad(u, ((0, 0), (1, 1))), jnp.pad(v, ((1, 1), (0, 0)))
        v_there = (V[:-1, 1:] + V[1:, 1:] + V[:-1, :-1] + V[1:, :-1]) / 4
        u_there = (U[1:, :-1] + U[1:, 1:] + U[:-1, :-1] + U[:-1, 1:]) / 4
        u, v = (
            (u + dt * (f * v_there - G * hx * (level[:, 1:] - level[:, :-1]) / dx))
            * (hx > 0),
            (v - dt * (turn * u_there + G * hy * (level[1:] - level[:-1]) / dy))
            * (hy > 0),
        )
        away = speed * level  # what leaves the box through its edges
        east = jnp.concatenate([-away[:, :1], u, away[:, -1:]], 1)
        north = jnp.concatenate([-away[:1] * dx[:1], v * wide, away[-1:] * dx[-1:]])
        return (
            level
            - dt
            * (
                (east[:, 1:] - east[:, :-1]) / dx + (north[1:] - north[:-1]) / (dy * dx)
            ),
            u,
            v,
        ), None

    def stretch(state, _):
        level = state[0][spots[0], spots[1]]
        return jax.lax.scan(one, state, None, every)[0], level

    still = jnp.zeros_like(depth)
    return jax.lax.scan(stretch, (start * wet, still[:, 1:], still[1:]), None, frames)[
        1
    ]


@lru_cache
def grid(box, spots, cell=CONFIG["cell"]):
    """What a run needs to know: the depths, the sizes of the cells, the step, the Coriolis parameter and the cells of the recorders."""
    lat, lon, depth = basin(box, cell)
    dy = EARTH * np.radians(cell)
    dx = dy * np.cos(np.radians(lat))[:, None]
    step = CONFIG["courant"] * (1 / np.sqrt(G * depth * (1 / dx**2 + 1 / dy**2)).max())
    every = int(np.ceil(CONFIG["every"] / step))
    at = np.array(
        [
            [int((a - lat[0]) / cell + 0.5), int((b - lon[0]) / cell + 0.5)]
            for a, b in spots
        ]
    ).T
    single = lambda a: np.asarray(a, np.float32)
    f = 2 * SPIN * np.sin(np.radians(lat))[:, None]
    return (
        single(depth),
        single(dx),
        single(dy),
        single(CONFIG["every"] / every),
        single(f),
        at,
    ), every


def simulate(source, box, spots, cell=CONFIG["cell"]):
    """The level [m] at the spots, (minutes, spots), for a slip of 1 m of the source: (middle along the trench, across it, length, width) in km."""
    numbers, every = grid(box, spots, cell)
    lat, lon, _ = basin(box, cell)
    start = uplift(jnp.asarray(source, float), lat[:, None], lon[None])
    return _run(
        jnp.asarray(start, jnp.float32),
        numbers,
        every,
        round(CONFIG[box]["hours"] * 3600 / CONFIG["every"]),
    )


def film(source, box, minutes, thin):
    """The level [m] of every `thin`-th cell at some minutes, for a slip of 1 m, and the cells' latitudes and longitudes."""
    lat, lon, _ = basin(box)
    lat, lon = lat[thin // 2 :: thin], lon[thin // 2 :: thin]
    spots = tuple((a, b) for a in lat.tolist() for b in lon.tolist())
    return (
        np.asarray(simulate(source, box, spots))[
            np.round(np.asarray(minutes) * 60 / CONFIG["every"]).astype(int)
        ].reshape(len(minutes), len(lat), -1),
        lat,
        lon,
    )
