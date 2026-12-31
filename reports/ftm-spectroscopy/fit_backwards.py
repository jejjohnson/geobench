"""What tutorial 7.3 shows: the sum of the lines in JAX, and gradients that go back to every number of the list.

PYTHONPATH=../../src uv run python fit_backwards.py
"""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from column import ATM, HERE, atmosphere, gas_lines, q_ratio
from lines import cross_section

from geobench.tutorials.settings import read_settings


ASKED = read_settings(__file__)
PATH = 1 + 1 / np.cos(np.radians(ASKED["sun"]))
KINDS = ("strength", "gamma_air", "n_air", "delta_air")


def scene(low, high):
    """The model grid, the pixels, and what each pixel sees of the grid."""
    pixels = np.arange(low, high, ASKED["every"])
    nu = np.arange(1e7 / (high + 1.0), 1e7 / (low - 1.0), ASKED["step"])
    spread = ASKED["width"] / np.sqrt(8 * np.log(2))
    sees = np.exp(-0.5 * ((1e7 / nu - pixels[:, None]) / spread) ** 2)
    return nu, pixels, sees / sees.sum(1, keepdims=True)


def moved(lines, change):
    """The list with changed numbers: shares of the strength, the width and the exponent, and cm-1/atm of the shift."""
    return lines._replace(
        strength=lines.strength * (1 + change["strength"]),
        gamma_air=lines.gamma_air * (1 + change["gamma_air"]),
        n_air=lines.n_air * (1 + change["n_air"]),
        delta_air=lines.delta_air + change["delta_air"],
    )


def model(nu, gas, air):
    """The optical depth straight up as a function of the changes of the list, a layer at a time."""
    _, lines, mass, sums = gas
    layers = (air.t_k, air.p_pa / ATM, air.air_column() * air.vmr["CH4"])

    @jax.checkpoint
    def layer(total, at, change):
        t, p, n = at
        return total + n * cross_section(
            nu, moved(lines, change), t, p, mass, q_ratio(sums, t)
        )

    def depth(change, warmer=0.0):
        t, p, n = layers
        go = lambda total, at: (layer(total, at, change), None)
        return jax.lax.scan(go, jnp.zeros_like(nu), (t + warmer, p, n))[0]

    return depth


if __name__ == "__main__":
    air = atmosphere()
    nu, pixels, sees = scene(*ASKED["window"])
    grid, sees = jnp.asarray(nu), jnp.asarray(sees)
    gas = gas_lines("CH4", nu[0] - 25, nu[-1] + 25, ASKED["weakest"])
    count = len(gas[0]["nu"])
    still = {k: jnp.zeros(count) for k in KINDS}
    depth = jax.jit(model(grid, gas, air))
    tau = depth(still)
    h2o = gas_lines("H2O", nu[0] - 25, nu[-1] + 25, ASKED["weakest_water"])
    wet = sum(
        n * jax.jit(cross_section)(grid, h2o[1], t, p, h2o[2], q_ratio(h2o[3], t), 0.0)
        for t, p, n in zip(
            air.t_k, air.p_pa / ATM, air.air_column() * air.vmr["H2O"], strict=True
        )
    )

    # the fit of a scene: the share of methane, the share of water, and the ground
    clear = jnp.exp(-PATH * ASKED["water"] * wet)
    light = lambda x, y, tau: sees @ (jnp.exp(-PATH * (x * tau + y * wet)))
    x = np.linspace(-1, 1, len(pixels))
    ground = np.stack([x**k for k in range(ASKED["bends"] + 1)], 1)
    seen = light(1.0, ASKED["water"], tau)
    by_gas, by_water = jax.jacfwd(light, (0, 1))(1.0, ASKED["water"], tau)
    H = np.column_stack([by_gas, by_water, ground * np.asarray(seen)[:, None]])
    gain = np.linalg.solve(H.T @ H, H.T)[0]
    noise = float(np.linalg.norm(gain) * ASKED["noise"])

    # one gradient: what every number of the list does to the methane
    wrong = jax.jit(
        lambda change, warmer=0.0: (
            jnp.asarray(gain) @ light(1.0, ASKED["water"], depth(change, warmer))
        )
    )
    back = jax.jit(jax.grad(wrong, (0, 1)))
    back(still, 0.0)
    start = time.perf_counter()
    slope, heat = jax.block_until_ready(back(still, 0.0))
    took_back = time.perf_counter() - start
    wrong(still)
    start = time.perf_counter()
    wrong(still).block_until_ready()
    took = time.perf_counter() - start
    checks = []
    order = np.argsort(-np.abs(np.asarray(slope["strength"])))
    for k in KINDS:
        for i in order[: ASKED["slope"]["lines"]]:
            h = ASKED["slope"]["step"] * (0.01 if k == "delta_air" else 1)
            up, down = (
                float(wrong({**still, k: still[k].at[i].set(s * h)})) for s in (1, -1)
            )
            checks.append([k, int(i), float(slope[k][i]), (up - down) / (2 * h)])
    heat_check = (float(wrong(still, 0.01)) - float(wrong(still, -0.01))) / 0.02

    # the classes of HITRAN: errors that every line has by itself, or that all lines share
    half = {**ASKED["half"], "delta_air": ASKED["shift"]}
    pushes = {k: np.asarray(slope[k]) * half[k] for k in KINDS}
    budget = {
        k: dict(alone=float(np.linalg.norm(v)), together=float(abs(v.sum())))
        for k, v in pushes.items()
    }
    rng = np.random.default_rng(ASKED["seed"])
    draws = np.array(
        [
            sum((v * rng.standard_normal(count)).sum() for v in pushes.values())
            for _ in range(ASKED["made"])
        ]
    )

    # a gas cell in the laboratory, and a fit of the list to it
    lab = ASKED["lab"]
    _, lines, mass, sums = gas
    who = np.argsort(-(np.abs(pushes["strength"]) + np.abs(pushes["gamma_air"])))[
        : lab["lines"]
    ]
    prior = np.concatenate(
        [np.full(who.size, half["strength"]), np.full(who.size, half["gamma_air"])]
    )
    cell_nu = jnp.arange(nu[0], nu[-1], lab["step"])
    ratio = q_ratio(sums, lab["temperature"])

    def cell(theta):
        s, g = jnp.split(theta, 2)
        change = {
            **still,
            "strength": still["strength"].at[who].set(s),
            "gamma_air": still["gamma_air"].at[who].set(g),
        }
        now = moved(lines, change)
        at = lambda p: jnp.exp(
            -lab["column"]
            * cross_section(cell_nu, now, lab["temperature"], p, mass, ratio)
        )
        return jnp.concatenate([at(p) for p in lab["pressures"]])

    cell = jax.jit(cell)
    slopes = jax.jit(jax.jacfwd(cell))
    true = prior * rng.standard_normal(prior.size)
    measured = np.asarray(cell(jnp.asarray(true))) + lab["noise"] * rng.standard_normal(
        len(lab["pressures"]) * cell_nu.size
    )
    theta = jnp.zeros(prior.size)
    path = []
    for _ in range(lab["rounds"]):
        J = np.asarray(slopes(theta))
        precision = J.T @ J / lab["noise"] ** 2 + np.diag(prior**-2)
        rest = measured - np.asarray(cell(theta)) + J @ np.asarray(theta)
        theta = jnp.asarray(np.linalg.solve(precision, J.T @ rest / lab["noise"] ** 2))
        path.append(float(np.sqrt(np.mean((np.asarray(theta) - true) ** 2))))
    after = np.linalg.inv(precision)
    push = np.concatenate(
        [np.asarray(slope["strength"])[who], np.asarray(slope["gamma_air"])[who]]
    )
    kept = np.setdiff1d(np.arange(count), who)
    left = sum(
        (v[kept] ** 2).sum() if k in ("strength", "gamma_air") else (v**2).sum()
        for k, v in pushes.items()
    )
    lab_out = dict(
        before=float(np.sqrt((push * prior) @ (push * prior))),
        after=float(np.sqrt(push @ after @ push)),
        rest=float(np.sqrt(left)),
        start=float(np.sqrt(np.mean(true**2))),
        path=path,
        gauge=float(abs(slope["strength"].sum()) * lab["gauge"]),
        truth=true.tolist(),
        found=np.asarray(theta).tolist(),
        error=np.sqrt(np.diag(after)).tolist(),
        prior=prior.tolist(),
        nu=gas[0]["nu"][who].tolist(),
        bias=[float(push @ true), float(push @ (true - np.asarray(theta)))],
    )

    out = dict(
        count=count,
        grid=len(nu),
        pixels=len(pixels),
        noise=noise,
        took=took,
        took_back=took_back,
        checks=checks,
        heat=[float(heat), heat_check],
        budget=budget,
        sum={k: float(np.asarray(slope[k]).sum()) for k in KINDS},
        spread=float(draws.std()),
        draws=draws.tolist(),
        all=float(np.sqrt(sum(b["alone"] ** 2 for b in budget.values()))),
        lab=lab_out,
        lines=dict(
            nu=gas[0]["nu"].tolist(),
            size=gas[0]["strength"].tolist(),
            energy=gas[0]["e_lower"].tolist(),
            **{k: np.asarray(slope[k]).tolist() for k in KINDS},
        ),
        scene=dict(
            pixels=pixels.tolist(),
            seen=np.asarray(seen).tolist(),
            clear=np.asarray(sees @ clear).tolist(),
            gain=gain.tolist(),
        ),
    )
    (HERE / "fits/backwards.json").write_text(json.dumps(out))
    print(
        {
            k: v
            for k, v in out.items()
            if k not in ("lines", "scene", "draws", "lab", "checks")
        }
    )
    print(
        {k: v for k, v in lab_out.items() if not isinstance(v, list) or len(v) < 9},
        checks[::3],
    )
