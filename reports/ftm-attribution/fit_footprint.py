"""The numbers of tutorial 24.1: particles that run backwards from a pixel."""

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from air import (
    ALONG,
    ASIDE,
    CELL,
    CONFIG as AIR,
    DEPTH,
    HERE,
    WindWithHeight,
    column_footprint,
    turbulence,
)
from field import LEAKS
from plumax.lagrangian import compute_footprint, simulate_lagrangian
from tracerax.advect import Langevin, Walls, integrate
from tracerax.particles import at_point, with_turbulent_velocity

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WIND = CONFIG["wind"]


def tracks():
    """Where some particles are, minute by minute, on their way back from a pixel
    (time, particle, x and z) in metres; the wind blows to the east."""
    rule, key = CONFIG["tracks"], jax.random.key(CONFIG["seed"])
    air, count = turbulence(WIND), rule["count"]
    start = at_point(jnp.zeros(3), count, release_time=0.0)
    heights = (jnp.arange(count) + 0.5) / count * DEPTH
    spread = start.position.at[:, 2].set(heights)
    start = eqx.tree_at(lambda s: s.position, start, spread)
    state = with_turbulent_velocity(start, air, key=key)
    motion = Langevin(WindWithHeight(WIND), air, Walls(bottom=0.0, top=DEPTH))
    seen = [state.position]
    for k in range(rule["minutes"]):
        state = integrate(
            state,
            motion,
            t0=0.0,
            duration=-rule["every"],
            step_size=AIR["step"],
            key=jax.random.fold_in(key, k),
        ).state
        seen.append(state.position)
    return np.array(seen)


if __name__ == "__main__":
    film = tracks()
    full = column_footprint(WIND)
    # how the answer shakes with the number of particles
    noise, one = [], None
    for count in CONFIG["counts"]:
        runs = np.array(
            [
                column_footprint(WIND, count, CONFIG["seed"] + 100 * k)
                for k in range(CONFIG["again"])
            ]
        )
        at = [round(d / CELL) for d in CONFIG["distances"]]
        middle = ASIDE[2] // 2
        here = runs[:, at, middle - 1 : middle + 1].mean(-1)
        true = full[at, middle - 1 : middle + 1].mean(-1)
        noise.append([rms(h / t - 1) for h, t in zip(here.T, true, strict=True)])
        if count == CONFIG["counts"][0]:
            few = runs[0]
    # a mast sees what lies close by
    mast, _, _ = compute_footprint(
        (-CELL / 2, 0.0, CONFIG["mast"]),
        turbulence(WIND),
        ALONG,
        ASIDE,
        wind=WindWithHeight(WIND, np.pi),
        n_particles=AIR["particles"] * 4,
        t_back=1.3 * AIR["reach"] / WIND,
        dt=AIR["step"],
        pbl_height=DEPTH,
        pbl_fraction=AIR["near_ground"] / DEPTH,
        seed=CONFIG["seed"],
    )
    # the same pair of leak and pixel, run forwards from the leak
    rule = CONFIG["forward"]
    run = simulate_lagrangian(
        1.0,
        (0.0, 0.0, rule["height"]),
        turbulence(WIND),
        (-CELL / 2, AIR["reach"] - CELL / 2, ALONG[2]),
        ASIDE,
        (0.0, DEPTH, 1),
        n_particles=rule["particles"],
        t_end=1.3 * AIR["reach"] / WIND,
        dt=AIR["step"],
        wind=WindWithHeight(WIND),
        pbl_height=DEPTH,
        seed=CONFIG["seed"],
    )
    forward = run["column_concentration"].values
    # torn plumes of about this wind, in the cells of the footprint
    with np.load(HERE / "fits/leaks.npz") as f:
        near = (f["wind"] > CONFIG["worlds"][0]) & (f["wind"] < CONFIG["worlds"][1])
        gas = f["gas"][near] * f["wind"][near, None, None]
    half = round(CELL / LEAKS["cell"])
    side = gas.shape[1] // half
    gas = gas.reshape(len(gas), side, half, -1, half).mean((2, 4))
    (HERE / "fits/footprint.json").write_text(
        json.dumps(
            dict(
                film=film[:, :, [0, 2]].round(0).tolist(),
                noise=noise,
                few=few.tolist(),
                full=full.tolist(),
                mast=mast.sum(1).tolist(),
                column=full.sum(1).tolist(),
                forward=forward.tolist(),
                torn=dict(
                    count=int(near.sum()),
                    mean=gas.mean(0).tolist(),
                    one=gas[0].tolist(),
                ),
            )
        )
    )
