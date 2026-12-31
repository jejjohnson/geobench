"""What tutorial 7.1 shows: HITRAN's lines, and what heat and pressure do to them.

PYTHONPATH=../../src uv run python fit_lines.py
"""

import json

import hapi
import jax.numpy as jnp
import numpy as np
from column import HERE, atmosphere, gas_lines, heights, q_ratio, sigma_at
from lines import CODES, pressure_width, speed_width, strength, voigt

from geobench.tutorials.settings import read_settings


ASKED = read_settings(__file__)
HALF = np.sqrt(
    2 * np.log(2)
)  # from the standard deviation of a bell to half its width at half its height
FULL = (4000.0, 6500.0)  # cm-1, the range of the tables


def pick(lines, where):
    return type(lines)(*(v[where] for v in lines))


def window(nm):
    return 1e7 / nm[1], 1e7 / nm[0]


def sticks():
    """The strength of each gas per bin, and how much of it is in each band."""
    edges = np.arange(FULL[0], FULL[1] + 1, ASKED["bins"])
    out = {}
    for gas in ("CH4", "H2O", "CO2", "N2O", "CO"):
        table = gas_lines(gas, *FULL)[0]
        nu, s = table["nu"], table["strength"]
        bands = {}
        for name, nm in ASKED["bands"].items():
            low, high = window(nm)
            inside = (nu > low) & (nu < high)
            bands[name] = [int(inside.sum()), float(s[inside].sum())]
        summed = np.histogram(nu, edges, weights=s)[0]
        out[gas] = dict(count=len(nu), bins=summed.tolist(), bands=bands)
    return dict(edges=edges.tolist(), gases=out)


def record(nu):
    """A record as HITRAN writes it."""
    with open(HERE / "lines/CH4.data") as file:
        rows = [
            r.rstrip("\n") for r in file if abs(float(r[3:15]) - nu) < ASKED["near"]
        ]
    return max(rows, key=lambda r: float(r[15:25]))


def at_height(air, z):
    """Pressure [atm] and temperature at a height, from the middles of the layers."""
    at = heights(air)
    p = np.exp(np.interp(z, at, np.log(np.asarray(air.p_pa) / 101325.0)))
    return float(p), float(np.interp(z, at, np.asarray(air.t_k)))


def against_hapi(gas, t, p):
    """The largest relative differences of the strengths and the widths from HAPI's own, over the lines."""
    table, lines, _, sums = gas
    mine = np.asarray(strength(lines, t, q_ratio(sums, t)))
    kinds = table["isotopologue"]
    q = {i: [hapi.partitionSum(6, int(i), x) for x in (t, 296.0)] for i in set(kinds)}
    theirs = [
        hapi.EnvironmentDependency_Intensity(s, t, 296.0, q[i][0], q[i][1], e, nu)
        for s, i, e, nu in zip(
            table["strength"], kinds, table["e_lower"], table["nu"], strict=True
        )
    ]
    wide = np.asarray(pressure_width(lines, t, p))
    theirs_wide = table["gamma_air"] * p * (296.0 / t) ** table["n_air"]
    return float(np.abs(mine / theirs - 1).max()), float(
        np.abs(wide / theirs_wide - 1).max()
    )


if __name__ == "__main__":
    air = atmosphere()
    low, high = window(ASKED["bands"]["TROPOMI"])
    whole = gas_lines("CH4", *FULL)
    table = whole[0]
    ranked = np.sort(table["strength"])[::-1]
    grown = ranked.cumsum() / ranked.sum()
    inside = np.flatnonzero((table["nu"] > low) & (table["nu"] < high))
    s = table["strength"][inside]
    temperatures = np.linspace(*ASKED["temperatures"])

    sums = whole[3]
    at = {
        t: np.asarray(strength(whole[1], t, q_ratio(sums, t)))
        for t in map(float, temperatures)
    }
    cold = np.asarray(strength(whole[1], ASKED["cold"], q_ratio(sums, ASKED["cold"])))
    strongest = inside[np.argsort(-s)[: ASKED["dots"]]]
    hot = ASKED["cold"] + ASKED["warmer"]
    warmer = np.asarray(strength(whole[1], hot, q_ratio(sums, hot))) / cold

    chosen = [
        int(
            np.argmin(
                np.where(
                    np.abs(table["nu"] - nu) < ASKED["near"], -table["strength"], 1
                )
            )
        )
        for nu in ASKED["records"]
    ]
    star = chosen[0]
    line = pick(whole[1], np.array([star]))
    mass, ratio = whole[2][star : star + 1], lambda t: q_ratio(sums, t)[star : star + 1]
    z = heights(air)
    p, t = np.asarray(air.p_pa) / 101325.0, np.asarray(air.t_k)
    crowd = [float(pressure_width(line, a, b)[0]) for a, b in zip(t, p, strict=True)]
    speed = [float(speed_width(line.nu, a, mass)[0]) * HALF for a in t]
    cross = float(np.interp(0, np.log(np.array(speed) / np.array(crowd)), z))

    offset = np.arange(*ASKED["zoom"])
    wide = np.linspace(-50, 50, 2_000_001)  # cm-1, for the area
    look = jnp.arange(*ASKED["look"])
    around = gas_lines("CH4", float(look[0]) - 25, float(look[-1]) + 25)
    shapes = []
    for height in ASKED["levels"]:
        pz, tz = at_height(air, height)
        sigma, gamma = (
            speed_width(line.nu, tz, mass)[0],
            pressure_width(line, tz, pz)[0],
        )
        size = float(strength(line, tz, ratio(tz))[0])
        shift = float(line.delta_air[0]) * pz
        shape = lambda x: size * voigt(jnp.asarray(x) - shift, sigma, gamma)
        shapes.append(
            dict(
                height=height,
                p=pz,
                t=tz,
                strength=size,
                shift=shift,
                gamma=float(gamma),
                doppler=float(sigma) * HALF,
                peak=float(shape(np.array([shift]))[0]),
                area=float(np.trapezoid(np.asarray(shape(wide)), wide)) / size,
                shape=np.asarray(shape(offset)).tolist(),
                sum=np.asarray(sigma_at(look, around, tz, pz)).tolist(),
            )
        )

    e = table["e_lower"][inside]
    codes = {}
    for name in CODES:
        codes[name] = {
            int(c): float(s[table[f"code_{name}"][inside] == c].sum() / s.sum())
            for c in sorted(set(table[f"code_{name}"][inside]))
        }
    out = dict(
        sticks=sticks(),
        records=[record(nu) for nu in ASKED["records"]],
        rank=dict(
            count=[int((grown < q).sum()) + 1 for q in ASKED["share"]],
            curve=grown[
                np.unique(np.geomspace(1, len(grown), 120).astype(int)) - 1
            ].tolist(),
            at=np.unique(np.geomspace(1, len(grown), 120).astype(int)).tolist(),
        ),
        heat=dict(
            temperatures=temperatures.tolist(),
            total=[float(v[inside].sum() / s.sum()) for v in at.values()],
            q=[float(q_ratio(sums, t)[star]) for t in at],
            everything=[float(v.sum() / table["strength"].sum()) for v in at.values()],
            strongest=[float(v[star] / table["strength"][star]) for v in at.values()],
            lines=dict(
                nu=table["nu"][strongest].tolist(),
                energy=table["e_lower"][strongest].tolist(),
                cold=(cold / table["strength"])[strongest].tolist(),
                size=table["strength"][strongest].tolist(),
            ),
            warmer=dict(
                total=float((cold * warmer)[inside].sum() / cold[inside].sum() - 1),
                by_energy=[
                    [
                        a,
                        float(
                            np.average(
                                warmer[inside][(e >= a) & (e < a + 100)],
                                weights=cold[inside][(e >= a) & (e < a + 100)],
                            )
                            - 1
                        ),
                    ]
                    for a in range(0, 1500, 100)
                ],
            ),
        ),
        width=dict(
            height=z.tolist(),
            collisions=crowd,
            speed=speed,
            cross=cross,
            p=p.tolist(),
            t=t.tolist(),
        ),
        numbers={
            k: [
                float(np.average(table[k][inside], weights=s)),
                *map(float, np.percentile(table[k][inside], [5, 95])),
            ]
            for k in ("gamma_air", "n_air", "delta_air", "e_lower")
        },
        shapes=shapes,
        offset=offset.tolist(),
        look=np.asarray(look).tolist(),
        codes=codes,
        check=against_hapi(whole, ASKED["cold"], ASKED["thin"]),
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/lines.json").write_text(json.dumps(out))
    print({k: v for k, v in out["rank"].items() if k == "count"}, out["check"], cross)
    print(
        [
            (
                x["height"],
                x["p"],
                x["t"],
                x["gamma"],
                x["doppler"],
                x["peak"],
                x["area"],
                x["shift"],
                x["strength"],
            )
            for x in shapes
        ]
    )
    print(
        out["heat"]["total"][::4],
        out["heat"]["everything"][::4],
        out["heat"]["warmer"],
        out["numbers"],
    )
    print({g: (v["count"], v["bands"]) for g, v in out["sticks"]["gases"].items()})
    print(codes)
    print(out["records"])
