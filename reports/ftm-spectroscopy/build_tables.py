"""The cross-sections of five gases on radtrax's grid, a file for each gas that `load_table` reads.

The same lines, laws and feet of 25 cm-1 as `python -m radtrax.spectroscopy.hitran`, but added up by `fast.py`, in minutes and not in hours. HAPI's own sum is the check, on a stretch of each gas.

PYTHONPATH=../../src uv run python build_tables.py
"""

import json
from concurrent.futures import ProcessPoolExecutor

import hapi
import numpy as np
from column import HERE, gas_lines, widths
from fast import sum_of_lines
from radtrax.spectroscopy.hitran import LUTGridConfig, build_lut_dataset, save_lut
from radtrax.spectroscopy.hitran.build import gas_config_for
from radtrax.spectroscopy.hitran.config import DEFAULT_VMR_NOMINAL
from radtrax.spectroscopy.table_cache import (
    GRIDS,
    HITRAN_VERSION,
    TABLE_VERSION,
    table_path,
)

from geobench.tutorials.settings import read_settings


ASKED = read_settings(__file__)
GRID = GRIDS[ASKED["grid"]]
WING = LUTGridConfig().wing_cm


def add_up(job):
    low, count, columns = job
    return sum_of_lines(low, GRID.nu_step_cm, count, *columns, wing=WING).astype("f4")


def against_hapi(name, gas, own):
    """The largest and the mean relative difference from HAPI's sum on a short stretch, at two knots."""
    low, high = ASKED["check"]["range"]
    count = round((high - low) / GRID.nu_step_cm)
    nu = low + GRID.nu_step_cm * np.arange(count)
    out = []
    for t, p in ASKED["check"]["knots"]:
        _, theirs = hapi.absorptionCoefficient_Voigt(
            SourceTables=name,
            WavenumberGrid=nu,
            Environment={"T": t, "p": p},
            Diluent={"air": 1 - own, "self": own},
            HITRAN_units=True,
            WavenumberWing=WING,
            WavenumberWingHW=0.0,
        )
        mine = add_up((low, count, widths(gas, own, t, p)))
        out.append(
            [
                t,
                p,
                float(np.abs(mine / theirs - 1).max()),
                float(mine.sum() / theirs.sum() - 1),
            ]
        )
    return out


if __name__ == "__main__":
    hapi.db_begin(str(HERE / "lines"))
    checks = {}
    with ProcessPoolExecutor(ASKED["jobs"]) as pool:
        for name in ASKED["gases"]:
            gas = gas_lines(name, GRID.nu_min_cm - WING, GRID.nu_max_cm + WING)
            own = DEFAULT_VMR_NOMINAL[name]
            config = gas_config_for(name, GRID)
            nu = np.arange(config.nu_min, config.nu_max, GRID.nu_step_cm)
            jobs = (
                (GRID.nu_min_cm, nu.size, widths(gas, own, t, p))
                for t in GRID.t_k
                for p in GRID.p_atm
            )
            sigma = np.stack(list(pool.map(add_up, jobs)), -1)
            knots = LUTGridConfig(
                T_grid=np.array(GRID.t_k),
                P_grid=np.array(GRID.p_atm),
                nu_step=GRID.nu_step_cm,
            )
            table = build_lut_dataset(
                config,
                knots,
                nu,
                sigma.reshape(nu.size, len(GRID.t_k), len(GRID.p_atm)),
                1e7 / nu,
            )
            table.attrs.update(
                radtrax_grid=GRID.name,
                radtrax_grid_key=GRID.key(),
                hitran_version=HITRAN_VERSION,  # the name that `load_table` looks for
                hitran_edition=ASKED["edition"],
                radtrax_table_version=TABLE_VERSION,
                method="added up by geobench reports/ftm-spectroscopy/fast.py, checked against HAPI",
            )
            path = table_path(name, GRID, cache_dir=HERE / "tables")
            save_lut(table, path.parent, name, filename=path.name)
            checks[name] = against_hapi(name, gas, own)
            print(name, path.name, f"{path.stat().st_size / 1e6:.0f} MB", checks[name])
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/checks.json").write_text(json.dumps(checks))
