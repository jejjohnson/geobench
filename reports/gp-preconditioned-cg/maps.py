"""All 55,456 readings in one solve: two maps, and how much the answer still moves after the residual is at 1 %.

    pixi run dvc repro reports/gp-preconditioned-cg/dvc.yaml:maps

Eight random probes are solved next to the readings. They give the effective dimension, `N − σ² tr(A⁻¹)`.
"""

import json
from datetime import date

import numpy as np
from model import (
    HERE,
    SEED,
    Settings,
    around,
    places,
    ships,
    solve_all,
    times_kernel,
    trend,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


RANK, TOLERANCE, TIGHT, PROBES = (
    CONFIG["rank"],
    CONFIG["tolerance"],
    CONFIG["tight"],
    CONFIG["probes"],
)
DAYS = {
    name: (date(*day) - date(2015, 1, 1)).days + 0.5
    for name, day in CONFIG["days"].items()
}
LON, LAT = np.arange(*CONFIG["lon"]), np.arange(*CONFIG["lat"])


if __name__ == "__main__":
    s = Settings(
        **json.loads((HERE / "fits/settings.json").read_text())["both"]["settings"]
    )
    sea = ships()
    line = trend(sea)
    y, where, N = around(sea, line), sea.where, len(sea.co2)
    lon, lat = (part.ravel() for part in np.meshgrid(LON, LAT))
    spots = np.concatenate(
        [places(lon, lat, np.full(len(lon), day)) for day in DAYS.values()]
    )
    kept = []

    def watch(v, left):
        if left[0] <= TOLERANCE and not kept:
            kept.append(v[:, :1].copy())

    signs = np.random.default_rng(SEED).choice([-1.0, 1.0], (N, PROBES))
    v, left = solve_all(where, np.column_stack([y, signs]), s, RANK, TIGHT, watch)
    loose, tight = times_kernel(spots, where, s, np.column_stack([kept[0], v[:, :1]])).T
    each = N - s.noise**2 * (signs * v[:, 1:]).sum(0)
    said = dict(
        rank=RANK, steps_to_1_percent=int(np.argmax(left[:, 0] <= TOLERANCE)), steps_to_tight=int(np.argmax(left[:, 0] <= TIGHT)),
        largest_change=np.abs(loose - tight).max(), typical_change=np.sqrt(((loose - tight) ** 2).mean()),
        effective_dimension=each.mean(), effective_dimension_bar=each.std() / np.sqrt(PROBES),
    )  # fmt: skip
    np.savez_compressed(
        HERE / "fits/maps.npz",
        lon=LON,
        lat=LAT,
        **{
            name: part.reshape(len(LAT), len(LON)).astype(np.float32)
            for name, part in zip(DAYS, np.split(tight, len(DAYS)), strict=True)
        },
    )
    (HERE / "fits/maps.json").write_text(
        json.dumps(said, indent=1, default=float) + "\n"
    )
    print(json.dumps(said, indent=1, default=float))
