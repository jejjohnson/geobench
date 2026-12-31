"""What tutorial 7.2 says about the tables: how far their knots are off, and what the whole column takes from the light.

PYTHONPATH=../../src uv run python fit_tables.py
"""

import json
import time

import numpy as np
from column import ATM, HERE, atmosphere, gas_lines
from fit_shapes import HIGH, LOW, at, column_depth, lost, same_light
from radtrax.spectroscopy import TableOpacity, load_table

from geobench.tutorials.settings import read_settings


ASKED = read_settings(__file__)
TABLES = HERE / "tables"


def kept(size, every):
    """Every so many of the knots, from the lowest, and always the last one."""
    return sorted({*range(0, size, every), size - 1})


def opacity(gas, table):
    return TableOpacity.from_datasets({gas: table})


def depth_of(gas, table, air):
    return np.asarray(opacity(gas, table)(air).sum(0))


if __name__ == "__main__":
    air = atmosphere()
    table = load_table("CH4", cache_dir=TABLES)
    short = table.isel(
        wavenumber=slice(*(int(round((v - 4000) / 0.01)) for v in (LOW, HIGH)))
    ).load()
    nu = LOW + 0.01 * np.arange(short.wavenumber.size)
    gas = gas_lines("CH4", LOW - 25, HIGH + 25)
    start = time.perf_counter()
    truth = column_depth(nu, gas, air)
    slow = time.perf_counter() - start
    whole = float(lost(truth).mean())
    percent = same_light(truth)

    def compare(depth):
        off = lost(depth) - lost(truth)
        return dict(
            percent=float(percent(lost(depth).mean())),
            read=float(same_light(depth)(whole)),
            worst=float(np.abs(off).max()),
            typical=float(np.sqrt((off**2).mean())),
        )

    knots = []
    for t in ASKED["knots"]["temperatures"]:
        for p in ASKED["knots"]["pressures"]:
            rows, columns = (
                kept(short.temperature.size, t),
                kept(short.pressure.size, p),
            )
            knots.append(
                dict(
                    pressures=len(columns),
                    temperatures=len(rows),
                    **compare(
                        depth_of(
                            "CH4", short.isel(temperature=rows, pressure=columns), air
                        )
                    ),
                )
            )
    read = opacity("CH4", short)
    read(air).block_until_ready()
    start = time.perf_counter()
    read(air).block_until_ready()
    quick = time.perf_counter() - start

    column = float(air.column("CH4"))
    p, t = np.asarray(air.p_pa) / ATM, np.asarray(air.t_k)
    shelves = []
    for height in ASKED["shelves"]:
        k = int(np.argmin(np.abs(np.cumsum(np.asarray(air.dz_m)) / 1e3 - 0.5 - height)))
        shelves.append(
            dict(
                height=height,
                p=float(p[k]),
                t=float(t[k]),
                **compare(column * at(nu, gas, float(t[k]), float(p[k]))),
            )
        )
    mean = dict(
        p=float(np.average(p, weights=np.asarray(air.air_column()))),
        t=float(np.average(t, weights=np.asarray(air.air_column()))),
    )
    shelves.append(
        dict(
            height="mean", **mean, **compare(column * at(nu, gas, mean["t"], mean["p"]))
        )
    )

    every = int(round(ASKED["mean"] / 0.01))
    takes = {}
    for name in ASKED["gases"]:
        depth = depth_of(name, load_table(name, cache_dir=TABLES).load(), air)
        takes[name] = lost(depth).reshape(-1, every).mean(1).astype("f4")
    knot = short.absorption_cross_section
    z = dict(
        pressure=short.pressure.values.tolist(),
        temperature=short.temperature.values.tolist(),
    )
    out = dict(
        knots=knots,
        shelves=shelves,
        slow=slow,
        quick=quick,
        grid=z,
        lost=whole,
        beyond=float(
            np.asarray(air.air_column() * (p < short.pressure.values.min())).sum()
            / np.asarray(air.air_column()).sum()
        ),
    )
    (HERE / "fits/tables.json").write_text(json.dumps(out))
    np.savez_compressed(
        HERE / "fits/tables.npz",
        **takes,
        **{
            f"slice_{k}": v
            for k, v in dict(
                sigma=knot.isel(wavenumber=slice(1300, 1800)).values.astype("f4"),
                nu=nu[1300:1800],
            ).items()
        },
    )
    print(json.dumps(out, indent=1))
