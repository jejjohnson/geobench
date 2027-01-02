"""The numbers of tutorial 6.1: a plume on plumax's grid, and what is wrong near the leak."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from grid import CONFIG as SHARED, LETTER, RATE, WIND, plume, save, widths
from plumax.les_fvm import (
    EddyDiffusivity,
    PrescribedWindField,
    make_grid,
    simulate_eulerian_dispersion,
    wind_field_from_callable,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
AT = np.array(CONFIG["at"])


def constant():
    """K = σ² U / 2x at the distance where it shall fit: across the wind, and upwards."""
    x = CONFIG["calibrated"]
    wide, tall = widths(LETTER, x)
    return float(wide**2 * WIND / (2 * x)), float(tall**2 * WIND / (2 * x))


def spread(k, x):
    """σ = √(2 K x / U)   [m]."""
    return np.sqrt(2 * k * np.maximum(x, 1.0) / WIND)


def radius_of(blob, flat, upright):
    """σ of the ball in which the leak starts, in m. It's round, and boxes are flat: a source
    that should stay in its box has to fit its height."""
    sides = (flat, upright)
    return CONFIG["blobs"][blob] * (max(sides) if blob == "usual" else min(sides))


def run(flat, upright, radius, k, side, every, field=None):
    """plumax's grid, the leak in the middle of a box on the ground."""
    box = CONFIG["box"]
    far = lambda a, b, d: (a, b, round((b - a) / d))
    east = far(box["west"], box["east"], flat)
    shift = flat / 2 if round(-box["west"] / flat * 2) % 2 == 0 else 0.0
    data = simulate_eulerian_dispersion(
        domain_x=(east[0] - shift, east[1] - shift, east[2]),
        domain_y=(-side / 2 - flat / 2, side / 2 - flat / 2, round(side / flat)),
        domain_z=far(0.0, box["high"], upright),
        t_start=0.0,
        t_end=CONFIG["seconds"],
        save_interval=every,
        emission_rate=RATE,
        source_location=(0.0, 0.0, upright / 2),
        source_radius=radius,
        uniform_wind=(WIND, 0.0, 0.0),
        eddy_diffusivity=k if field is None else field,
        dt0=CONFIG["step"],
    )
    return data


def along(data, upright):
    """Along the axis: the gas on the ground, the column, and the width of the column."""
    c = data.concentration.values[-1].astype(float)
    x, y = data.x.values.astype(float), data.y.values.astype(float)
    column = c.sum(0) * upright
    middle = np.argmin(np.abs(y))
    there = np.maximum(column, 0)  # a trace is a little below zero upwind of the leak
    wide = np.sqrt((there * y[:, None] ** 2).sum(0) / np.maximum(there.sum(0), 1e-30))
    return dict(x=x, ground=c[0, middle], column=column[middle], wide=wide, map=column)


def budget(data, flat, upright):
    """What went in, what is there and what has left by the eastern wall   [kg]."""
    c = data.concentration.values.astype(float)
    t = data.time.values.astype(float)
    there = c.sum((1, 2, 3)) * flat**2 * upright
    through = WIND * c[:, :, :, -1].sum((1, 2)) * flat * upright  # kg/s
    left = np.concatenate([[0], np.cumsum((through[1:] + through[:-1]) / 2 * np.diff(t))])
    return dict(time=t, let_go=RATE * t, there=there, left=left)


class Floored(eqx.Module):
    """A wind that doesn't blow through the floor or the lid. plumax takes the upward wind
    at a wall as the one in the cell beside it; here it is zero."""

    inner: PrescribedWindField

    def __call__(self, t):
        u, v, w = self.inner(t)
        return u, v, w.at[0].set(-w[1]).at[-1].set(-w[-2])


def front():
    """Two winds that meet: u = A(x) (1 − 2 z/H) and w = −A′(x) z (1 − z/H)."""
    rule = CONFIG["front"]
    high, flat, upright = rule["high"], rule["flat"], rule["upright"]
    size = lambda a, d: round(2 * a / d)
    x = (-rule["wide"], rule["wide"], size(rule["wide"], flat))
    y = (-rule["side"] - flat / 2, rule["side"] - flat / 2, size(rule["side"], flat))
    z = (0.0, high, round(high / upright))
    mean, half = (rule["west"] + rule["east"]) / 2, (rule["west"] - rule["east"]) / 2
    ground = lambda e: mean - half * jnp.tanh(e / rule["thick"])

    def flow(_, e, n, up):
        s = up / high
        # between two walls of a box: what comes in goes up
        rise = -(ground(e + flat / 2) - ground(e - flat / 2)) / flat * high
        # the mean of two neighbours is the wind on the face between them
        return ground(e) * (1 - 2 * s), jnp.zeros_like(e), rise * (s * (1 - s) + (upright / high) ** 2 / 4)

    wind = wind_field_from_callable(make_grid(x, y, z), flow)
    common = dict(
        domain_x=x, domain_y=y, domain_z=z, t_start=0.0, source_location=(rule["leak"], 0.0, upright / 2),
        source_radius=radius_of("one", flat, upright), eddy_diffusivity=(rule["k"], rule["k"]), dt0=CONFIG["step"],
    )
    even = {}
    for name, w in dict(open=wind, floored=Floored(wind)).items():
        out = simulate_eulerian_dispersion(
            **common, wind_field=w, t_end=rule["even"], save_interval=rule["even"], emission_rate=0.0,
            bc_x=("outflow", "outflow"), initial_concentration=jnp.ones((z[2], y[2], x[2])),
        ).concentration.values[-1]
        even[name] = [float(out.min()), float(out.max())]
    data = simulate_eulerian_dispersion(
        **common, wind_field=Floored(wind), t_end=rule["seconds"], save_interval=rule["every"],
        emission_rate=RATE, bc_x=("dirichlet", "dirichlet"),
    )
    c = data.concentration.values.astype(float)
    e, n, up = (data[a].values.astype(float) for a in "xyz")
    wide = spread(rule["k"], e - rule["leak"])
    formula = np.where(e > rule["leak"], plume(0, 0, upright / 2, wide, wide), 0.0)
    return dict(
        even=even, time=data.time.values, x=e, z=up, side=c.sum(2) * flat, above=c.sum(1) * upright,
        ground=c[:, 0, np.argmin(np.abs(n))], formula=formula,
        stays=c.sum((1, 2, 3)) * flat**2 * upright,
    )


if __name__ == "__main__":
    k = constant()
    out, maps = dict(k=k), {}
    for name, (flat, upright) in CONFIG["runs"].items():
        for blob in CONFIG["blobs"]:
            data = run(flat, upright, radius_of(blob, flat, upright), k, CONFIG["box"]["side"], CONFIG["every"])
            row = along(data, upright)
            maps[f"{blob}_{name}"] = row.pop("map")
            # the formula with the same K, and its mean over each box
            x = row["x"]
            wide, tall = spread(k[0], x), spread(k[1], x)
            row["says"] = np.where(x > 0, plume(x, 0, upright / 2, wide, tall), 0)
            row["says_column"] = np.where(x > 0, RATE / (np.sqrt(2 * np.pi) * WIND * wide), 0)
            out[f"{blob}_{name}"] = row | dict(budget=budget(data, flat, upright))
            pick = lambda v: np.interp(AT, x, v)
            print(name, blob, "ground", np.round(pick(row["ground"]) / pick(row["says"]), 2), "column", np.round(pick(row["column"]) / pick(row["says_column"]), 2), "wide", np.round(pick(row["wide"])), np.round(spread(k[0], AT)), flush=True)
            b = out[f"{blob}_{name}"]["budget"]
            print("   budget", [round(float(b[q][-1]), 1) for q in ("let_go", "there", "left")], "off by", float(np.abs(b["let_go"] - b["there"] - b["left"]).max().round(2)), flush=True)
    rule = CONFIG["changing"]
    flat, upright, side = rule["size"], rule["upright"], rule["side"]
    probe = run(flat, upright, radius_of("one", flat, upright), k, side, CONFIG["seconds"])
    x = np.maximum(probe.x.values.astype(float), 1.0)
    grow = lambda c: np.array([(widths(LETTER, q + 0.5)[c] ** 2 - widths(LETTER, q - 0.5)[c] ** 2) * WIND / 2 for q in x])
    shape = (probe.z.size, probe.y.size, probe.x.size)
    field = EddyDiffusivity(*(jnp.broadcast_to(jnp.asarray(grow(c), "float32"), shape) for c in (0, 1)))
    row = along(run(flat, upright, radius_of("one", flat, upright), k, side, CONFIG["seconds"], field), upright)
    row.pop("map")
    wide, tall = widths(LETTER, x)
    row |= dict(briggs=wide, says=plume(x, 0, upright / 2, wide, tall), k=grow(0))
    second, beyond = rule["second"], rule["beyond"]
    w = lambda q: float(widths(LETTER, q)[0])
    row["second"] = dict(gets=np.sqrt(w(second + beyond) ** 2 - w(second) ** 2), should=w(beyond))
    out["changing"] = row
    print("changing", np.round(np.interp(AT, x, row["wide"])), np.round(np.interp(AT, x, wide)), np.round(np.interp(AT, x, row["ground"]) / np.interp(AT, x, row["says"]), 2), row["second"])
    f = front()
    maps |= dict(front_side=f.pop("side"), front_above=f.pop("above"))
    out["front"] = f
    print("front", f["even"], np.round(f["stays"]), np.round(f["ground"][-1][::5] * SHARED["ppm"], 1), np.round(f["formula"][::5] * SHARED["ppm"], 1))
    save("grid", out)
    np.savez_compressed("fits/grid_maps.npz", **{n: m.astype("float32") for n, m in maps.items()})
