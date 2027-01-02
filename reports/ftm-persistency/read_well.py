"""Writes what the detector reads in the 145 passes over the well: `fits/well.npz`."""

import numpy as np
from plant import HERE
from watch import CONFIG, leaking, record


if __name__ == "__main__":
    (HERE / "fits").mkdir(exist_ok=True)
    found = record()
    noise = np.median(found["empty"], 1)
    np.savez_compressed(
        HERE / "fits/well.npz",
        **found,
        noise=noise,
        usable=noise <= CONFIG["usable"],
        leaking=leaking(found["days"]),
    )
