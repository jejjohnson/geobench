"""Writes `fits/footprints.npz`: the footprint of one pixel for several winds."""

import numpy as np
from air import HERE, column_footprint

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    speeds = np.array(CONFIG["speeds"])
    made = np.stack([column_footprint(float(u)) for u in speeds])
    made = (made + made[:, :, ::-1]) / 2  # the air has no favourite side
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/footprints.npz", speeds=speeds, values=made.astype("float32")
    )
