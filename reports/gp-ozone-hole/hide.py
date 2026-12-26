"""Hide each orbit in turn and predict it from the 13 others.

    pixi run dvc repro reports/gp-ozone-hole/dvc.yaml:hide

Only squares of 50 km that no other orbit saw count, and there every 20th pixel. The low rank priors leave out the
sums of the hidden orbit; the exact GP on every thousandth reading is solved again. The settings are from all
readings: three numbers, whose eight draws agree within a few per cent.
"""

import json

import numpy as np
import pandas as pd
from model import HERE, ORBITS, RIM, SEED, Kiss, Nystrom, Settings, Waves, add_orbits, crowd, kernel, read_day, solve, total
from scipy.linalg import cholesky, solve_triangular


SQUARE, EVERY, THIN, BINS, DRAWS = 50.0, 20, 1000, 24, 4000


def only_one(day):
    """The readings in squares that a single orbit saw."""
    column, row = (np.floor(day.where / SQUARE).astype(int) + 200).T
    square = row * 400 + column
    seen = sum((np.bincount(square[day.orbit == orbit], minlength=400**2) > 0).astype(int) for orbit in range(ORBITS))
    return seen[square] == 1


def latitude_means(where, y, new):
    """The mean of each of 24 rings of the same width on the map."""
    ring = lambda x: np.minimum((np.hypot(*x.T) / RIM * BINS).astype(int), BINS - 1)
    return (np.bincount(ring(where), y, minlength=BINS) / np.maximum(np.bincount(ring(where), minlength=BINS), 1))[ring(new)]


def with_own_errors(x, y, errors, s, new):
    root = cholesky(kernel(x, x, s) + np.diag(errors), lower=True)
    cross = solve_triangular(root, kernel(x, new, s), lower=True)
    return cross.T @ solve_triangular(root, y, lower=True), s.size**2 - (cross**2).sum(0)


if __name__ == "__main__":
    s = Settings(**json.loads((HERE / "fits/settings.json").read_text())["settings"])
    cell = json.loads((HERE / "fits/shared.json").read_text())["cell"]
    day = read_day()
    y = day.ozone - day.ozone.mean()
    errors = {"alone": np.full(len(y), s.noise**2), "shared": s.noise**2 * crowd(day.where, day.orbit, cell)}
    rows = np.flatnonzero(only_one(day))[::EVERY]
    table = pd.DataFrame(dict(orbit=day.orbit[rows], x=day.where[rows, 0], y=day.where[rows, 1], truth=y[rows]))
    said = dict(share=only_one(day).mean(), readings=len(rows), rows={})

    def keep(way, orbit, mean, var=None):
        here = table["orbit"] == orbit
        table.loc[here, way] = mean
        if var is not None:
            table.loc[here, f"{way}_var"] = var

    new = lambda orbit: day.where[rows[day.orbit[rows] == orbit]]
    thin = np.arange(0, len(y), THIN)
    thin_errors = {"alone": np.full(len(thin), s.noise**2), "shared": s.noise**2 * crowd(day.where[thin], day.orbit[thin], cell)}
    for orbit in range(ORBITS):
        others = day.orbit != orbit
        keep("latitude", orbit, latitude_means(day.where[others], y[others], new(orbit)))
        seen = thin[others[thin]]
        for kind, own in thin_errors.items():
            keep(f"thousandth_{kind}", orbit, *with_own_errors(day.where[seen], y[seen], own[others[thin]], s, new(orbit)))
    for name, patterns in {"waves_3": Waves(3, s), "nystrom_400": Nystrom(400, s), "kiss_200": Kiss(200.0, s)}.items():
        for kind, own in errors.items():
            sums = add_orbits(patterns, day, y, 1 / own)
            for orbit in range(ORBITS):
                after = solve(patterns, total([part for k, part in enumerate(sums) if k != orbit]))
                keep(f"{name}_{kind}", orbit, *after.predict(new(orbit))[:2])
            print(name, kind, flush=True)

    ways = [way for way in table if f"{way}_var" in table or way == "latitude"]
    square = table[ways].sub(table["truth"], axis=0) ** 2
    sums, counts = (square.groupby(table["orbit"]).sum().to_numpy(), table.groupby("orbit").size().to_numpy())
    # whole orbits drawn again
    draw = np.random.default_rng(SEED).integers(ORBITS, size=(DRAWS, ORBITS))
    again = np.sqrt(sums[draw].sum(1) / counts[draw].sum(1)[:, None])
    last = ways.index("kiss_200_shared")
    for k, way in enumerate(ways):
        said["rows"][way] = dict(
            rmse=np.sqrt(square[way].mean()),
            bar=again[:, k].std(),
            gain_of_kiss=[*np.percentile(again[:, k] - again[:, last], (2.5, 97.5))],
            by_orbit=np.sqrt(sums[:, k] / counts).tolist(),
        )
        if way != "latitude":
            var = table[f"{way}_var"] + s.noise**2
            said["rows"][way] |= dict(inside=(square[way] <= 4 * var).mean(), bar_of_reading=np.sqrt(var).mean())
    table.iloc[::10].to_csv(HERE / "fits/hidden.csv", index=False, float_format="%.2f")
    (HERE / "fits/hidden.json").write_text(json.dumps(said, indent=1, default=float) + "\n")
    print(pd.DataFrame(said["rows"]).T.drop(columns="by_orbit").to_string())
