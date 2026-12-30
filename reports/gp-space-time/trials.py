"""Hide one satellite after the other and predict its readings from the other six: `fits/hidden.csv`, `fits/hidden_passes.csv`.

Every model is fitted without the hidden satellite:

- `space_time`: the sea in space and time, and an offset for every pass
- `no_offsets`: the same without the offsets
- `three_days`: one map from the readings of the three days around the hidden pass, as if the sea stood still
- `ten_days`: the same with ten days
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from model import HERE, Solved, Tracks, fit, readings

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


MODELS = CONFIG["models"]
DAYS = CONFIG["days"]


def trial(job):
    satellite, model = job
    table, window = readings(), MODELS[model]
    hidden, seen = (
        table[table["satellite"] == satellite],
        table[table["satellite"] != satellite],
    )
    seen = seen.assign(
        y=seen["y"] - seen["y"].mean()
    )  # the mean of what the model may see
    if window is None:
        tracks = Tracks(seen)
        s, found = fit(tracks, fixed={"offset": 0.0} if model == "no_offsets" else {})
        mean, sd = Solved(s, tracks).sea(hidden["x"], hidden["z"], hidden["day"])
    else:
        # settings from the windows that follow one another, predictions from one centred on every hidden pass
        turn = (seen["day"] // window).to_numpy()
        s, found = fit(
            [Tracks(seen[turn == k], still=True) for k in np.unique(turn)],
            fixed={"memory": np.inf},
        )
        mean, sd = np.empty(len(hidden)), np.empty(len(hidden))
        for number in hidden["pass"].unique():
            here = (hidden["pass"] == number).to_numpy()
            middle = np.clip(hidden["day"][here].iloc[0], window / 2, DAYS - window / 2)
            around = Tracks(
                seen[(seen["day"] - middle).abs() <= window / 2], still=True
            )
            mean[here], sd[here] = Solved(s, around).sea(
                hidden["x"][here], hidden["z"][here], hidden["day"][here]
            )
    mean = mean + table.loc[seen.index, "y"].mean()
    out = pd.DataFrame(
        dict(
            satellite=satellite,
            number=hidden["pass"],
            model=model,
            lon=hidden["lon"],
            lat=hidden["lat"],
            day=hidden["day"],
            x=hidden["x"],
            z=hidden["z"],
            y=hidden["y"],
            mean=mean,
        )
    )
    # the error bar of a reading: the sea, the offset of its pass and the noise
    out["sd"] = np.sqrt(sd**2 + s["offset"] ** 2 + s["noise"] ** 2)
    return out, dict(
        satellite=satellite, model=model, score=-found.fun, ended=found.message, **s
    )


def scores(table):
    left = table["y"] - table["mean"]
    density = -0.5 * (left / table["sd"]) ** 2 - np.log(
        table["sd"] * np.sqrt(2 * np.pi)
    )
    return pd.Series(
        dict(
            readings=len(table),
            spread=table["y"].std(),
            error=np.sqrt((left**2).mean()),
            bar=table["sd"].mean(),
            inside=(left.abs() < 2 * table["sd"]).mean(),
            log_density=density.mean(),
        )
    )


if __name__ == "__main__":
    satellites = readings()["satellite"].unique()
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(trial, product(satellites, MODELS)))
    table, settings = (
        pd.concat([t for t, _ in found]),
        pd.DataFrame([s for _, s in found]),
    )
    by = (
        table.groupby(["model", "satellite"], sort=False)
        .apply(scores, include_groups=False)
        .reset_index()
    )
    pooled = (
        table.groupby("model", sort=False)
        .apply(scores, include_groups=False)
        .reset_index()
        .assign(satellite="all")
    )
    (HERE / "fits").mkdir(exist_ok=True)
    pd.concat([by, pooled]).merge(
        settings, how="left", on=["model", "satellite"]
    ).to_csv(HERE / "fits/hidden.csv", index=False, float_format="%.5g")
    table.to_csv(HERE / "fits/hidden_passes.csv", index=False, float_format="%.4f")
    print(
        pooled.round(3).to_string(),
        by.pivot(index="satellite", columns="model", values="error")
        .round(2)
        .to_string(),
        sep="\n",
    )
    print(
        settings.drop(columns="ended").round(2).to_string(), settings["ended"].unique()
    )
