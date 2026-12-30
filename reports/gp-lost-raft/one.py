"""The buoy of the page, lost once, with everything that the figures need.

pixi run dvc repro reports/gp-lost-raft/dvc.yaml:one
"""

import json

import numpy as np
from drift import AHEAD, STEPS, WAYS, lost
from model import HERE, KM, Maps, km, tracks

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    name, day = CONFIG["buoy"], CONFIG["day"]
    part, maps, seen = lost(name, day, keep=True), Maps(), tracks()
    home = seen[name, day]
    for r in part["rows"]:
        print(
            r["k"],
            {
                k: round(r[k], 2)
                for k in (
                    "away",
                    "exact_km",
                    "exact_sd",
                    "line_sd",
                    "celsius",
                    "known_mean",
                    "exact_mean",
                    "particles_mean",
                    "place_var",
                    "map_var",
                    "known_nats",
                    "exact_nats",
                    "particles_nats",
                    "exact_cold",
                    "particles_cold",
                )
            },
        )
    kept = part["kept"]
    lat, lon = maps.axes["water"]
    half, narrow = CONFIG["half"], np.cos(np.radians(home[0])) * KM
    i = np.flatnonzero(abs(lat - home[0]) * KM < half)
    j = np.flatnonzero(abs(lon - home[1]) * narrow < half)
    before = np.array(
        [km(seen[name, d], home) for d in range(day - 7, day + 1) if (name, d) in seen]
    )
    np.savez_compressed(
        HERE / "fits/one.npz",
        home=home[:2], before=before, k=[r["k"] for r in part["rows"]],
        truth=[q["truth"] for q in kept], celsius=[q["celsius"] for q in kept],
        cloud=np.array([q["cloud"] for q in kept], "float32"), warm=np.array([q["warm"] for q in kept], "float32"), warm_var=np.array([q["warm_var"] for q in kept], "float32"),
        **{f"{o}_m": [q["means"][o] for q in kept] for o in (*WAYS, "particles")}, **{f"{o}_S": [q["covs"][o] for q in kept] for o in (*WAYS, "particles")},
        water=maps.water[day : day + AHEAD + 1][:, i][:, :, j, 0], north=(lat[i] - home[0]) * KM, east=(lon[j] - home[1]) * narrow,
    )  # fmt: skip
    (HERE / "fits/one.json").write_text(
        json.dumps(dict(rows=part["rows"], steps=STEPS), indent=1)
    )
