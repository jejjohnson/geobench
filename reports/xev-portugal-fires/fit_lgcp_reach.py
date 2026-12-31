"""How far the field of a log-Gaussian Cox process reaches, on finer and finer meshes, for tutorial 21.3. An hour on four cores.

pixi run dvc repro reports/xev-portugal-fires/dvc.yaml:fit_lgcp_reach
"""

import json

import numpy as np
from cox import Cox, mean_rate
from fires import HERE, Land, fit_rate, gain
from fit_covariates import with_level
from fit_lgcp import CONFIG as FIT, halves, table

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.fourier_field import matern_fourier_values


CONFIG = read_settings(__file__)


def made_counts(land, Z, own, one):
    """Counts from a recipe: the slopes of the land alone and a field with a known range.

    With `own` the rate of each cell is also multiplied by a number of its own, with mean 1.
    """
    made = CONFIG["made"]
    rng = np.random.default_rng([CONFIG["seed"], one])
    counts = land.counts(land.fires[land.fires.year == FIT["year"]])
    X = with_level(Z)
    rate = land.area * np.exp(X @ fit_rate(X, counts, land.area)[0])
    # drawn from many waves, without a mesh; the range is sqrt(8) / k, so with smoothness 1 it's two lengths
    field = matern_fourier_values(
        land.middle, made["reach"] / 2, made["size"] ** 2, 1.0, made["waves"], rng
    )
    rate = rate * np.exp(np.asarray(field))
    rate = rate * counts.sum() / rate.sum()
    if own:
        size = made["own"] ** -2
        rate = rate * rng.gamma(size, 1 / size, len(rate))
    return rng.poisson(rate).astype(float)


def job(kind, edge, one):
    """One fit on one mesh, to the fires, to each place once, to a made summer, or to half of the fires."""
    land = Land()
    fires = land.fires[land.fires.year == FIT["year"]]
    cox = Cox(land, edge)
    hidden, part = None, 1.0
    if kind == "half":
        counts, hidden = halves(land, fires)
        part = FIT["part"]
    elif kind == "places":
        counts = land.counts(fires.drop_duplicates(["x", "y"]))
    elif kind == "fires":
        counts = land.counts(fires)
    else:
        counts = made_counts(land, cox.Z, kind == "made with own", one)
    found = cox.fit(counts, part=part)
    out = dict(
        kind=kind, edge=edge, one=one, nodes=cox.nodes, fires=int(counts.sum())
    ) | table(found)
    if hidden is not None:
        rate = mean_rate(*cox.log_rate(found))
        out["gain"] = gain(rate / (rate * land.area).sum(), hidden, land)
    return out


if __name__ == "__main__":
    edges, sets = CONFIG["edges"], range(CONFIG["made"]["sets"])
    # the finest meshes first, since they take longest
    tasks = [(kind, e, 0) for kind in ("fires", "places", "half") for e in edges[kind]]
    tasks += [
        (kind, e, i)
        for kind in ("made", "made with own")
        for e in edges["made"]
        for i in sets
    ]
    tasks.sort(key=lambda t: t[1])
    rows = run_jobs(job, tasks, cores=CONFIG["workers"], tasks_per_process=1)
    out = {}
    for row in sorted(rows, key=lambda r: (-r["edge"], r["one"])):
        out.setdefault(row.pop("kind"), []).append(row)
    for kind, many in out.items():
        for r in many:
            print(kind, r["edge"], r["one"], np.round(r["dials"]["reach"], 1))
    (HERE / "fits/lgcp_reach.json").write_text(json.dumps(out))
