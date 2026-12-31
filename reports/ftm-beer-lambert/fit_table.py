"""Methane's cross-sections in the slab, from the lines of HITRAN with radtrax's Voigt sum.

pixi run dvc repro reports/ftm-beer-lambert/dvc.yaml:fit_table
"""

import numpy as np
from gas import HERE
from radtrax.spectroscopy.hitran import (
    GasConfig,
    LUTGridConfig,
    build_lut_dataset,
    compute_absorption_lut,
)

from geobench.tutorials.settings import read_settings


if __name__ == "__main__":
    own = read_settings(__file__)
    gas = GasConfig("CH4", 6, *own["range"])
    grid = LUTGridConfig(
        T_grid=np.array(own["temperatures"]),
        P_grid=np.array(own["pressures"]),
        nu_step=own["step"],
    )
    table = build_lut_dataset(
        gas, grid, *compute_absorption_lut(gas, grid, cache_dir=HERE / "lines", progress=False)
    )
    del table.attrs["creation_date"]  # the same lines give the same file
    (HERE / "fits").mkdir(exist_ok=True)
    table.to_netcdf(HERE / "fits/table.nc")
    print(table.absorption_cross_section.max().item())
