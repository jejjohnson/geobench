"""Is a smaller error bar a better one? Leave out the floats with a fix, half of them at a time, and predict them.

    pixi run dvc repro reports/gp-every-unknown/dvc.yaml:left_out

Only floats with a fix, because for the others we don't know the place to compare at.
"""

import os


os.environ |= {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}  # one thread a fit

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fit import best_settings, open_up
from model import HERE, NODES, north_of, readings


SWEEPS = 600
MODELS = {
    "1110": (True, True, True, False),
    "1111": (True, True, True, True),
    "0000": (False,) * 4,
    "1100": (True, True, False, False),
    "0011": (False, False, True, True),
}


def predict(job):
    """Predict the readings of the floats in `out` with one model that has not seen them."""
    name, out = job
    table, mean, factor = readings()
    gone = (
        table["float"].isin(out).to_numpy()
    )  # also its profiles without a fix, which were placed with its fixes
    left = gone & table["fixed"].to_numpy()
    rest, there = (
        table[~gone].reset_index(drop=True),
        table.loc[left, ["east", "north"]].to_numpy(),
    )
    mean, factor = mean[~gone], factor[np.ix_(~gone, ~gone)]
    known = best_settings(rest, mean, factor, False)[0]
    _, guess, sd, _, rough, *_ = open_up(
        (MODELS[name], known, rest, mean, factor, there), SWEEPS
    )
    noise = np.mean([np.interp(north_of(there), NODES, one) ** 2 for one in rough], 0)
    return table.loc[left, ["float", "lat", "lon", "t300"]].assign(
        model=name, guess=guess, sd=np.sqrt(sd**2 + noise)
    )


if __name__ == "__main__":
    table = readings()[0]
    names = sorted(table.loc[table["fixed"], "float"].unique())
    with ProcessPoolExecutor(4) as pool:
        rows = pd.concat(
            pool.map(
                predict, [(name, names[half::2]) for name in MODELS for half in (0, 1)]
            )
        )
    rows.to_csv(HERE / "fits/left_out.csv", index=False, float_format="%.4f")
    rows["off"] = rows["t300"] - rows["guess"]
    rows["inside"], rows["score"] = (
        np.abs(rows["off"]) < rows["sd"],
        -0.5 * (rows["off"] / rows["sd"]) ** 2 - np.log(rows["sd"]),
    )
    each = rows.groupby("model")
    print(
        pd.DataFrame(
            dict(
                count=each.size(),
                error=np.sqrt(each["off"].apply(lambda v: np.mean(v**2))),
                said=np.sqrt(each["sd"].apply(lambda v: np.mean(v**2))),
                inside=each["inside"].mean(),
                score=each["score"].mean(),
            )
        )
        .round(3)
        .to_string()
    )
