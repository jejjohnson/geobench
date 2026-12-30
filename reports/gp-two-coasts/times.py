"""What a score costs on 18 June 2013 with finer and finer nodes. Run it alone on the machine.

    OPENBLAS_NUM_THREADS=1 pixi run python reports/gp-two-coasts/times.py

Writes `fits/times.csv`, a row per spacing: nodes, readings, entries and multiplications of the sparse factor, and the
best seconds of one score by the neighbours, by the patterns and with the full covariance of the readings, and of the
two things that the patterns need first: the eigenvectors, and the matrix of the night. The full covariance is left out
above `DENSE` readings, where it would only be slow.
"""

import json

import numpy as np
import pandas as pd
from scipy.sparse.linalg import eigsh

import model
from geobench.core.timing import best_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SPACINGS = CONFIG["spacings"]  # km
DENSE, REPEATS = CONFIG["dense"], CONFIG["repeats"]


def one(h, night, settings, counts):
    k = night.dates.index("2013-06-18")
    sea = model.sea(night.land, night.x, night.y, h)
    field = model.on_nodes(sea, night.sst[k], night.x, night.y)
    seen = np.flatnonzero(np.isfinite(field))
    y = field[seen] - field[seen].mean()
    theta = (
        settings["water"]["reach"],
        settings["water"]["size"],
        settings["water"]["noise"],
    )
    lu, _ = model._factor(model.precision(sea, *theta[:2])[0])
    column = np.diff(lu.L.tocsc().indptr).astype(float)
    row = dict(
        h=h,
        nodes=len(sea.cell),
        readings=len(seen),
        entries=int(lu.L.nnz),
        multiplications=float((column**2).sum() / 2),
    )
    row["neighbours"] = best_seconds(
        lambda: model.neighbours(sea, seen, y, theta), REPEATS
    )
    row["dense"] = (
        best_seconds(
            lambda: model.straight(sea.xy, seen, y, theta), 3 if len(seen) < 2000 else 1
        )
        if len(seen) < DENSE
        else np.nan
    )

    def by_patterns(share, find):
        """The three bills of the patterns: finding them, the matrix of the night, and a score."""
        found = []
        row[f"eigen_{share}"] = best_seconds(lambda: found.append(find()), 1)
        lam, U = np.maximum(found[0][0], 0), found[0][1]
        S = U[seen]
        row[f"night_{share}"] = best_seconds(lambda: S.T @ S, REPEATS)
        night_of = lam, h, S.T @ S, S.T @ y, y @ y, len(y), theta
        row[f"score_{share}"] = best_seconds(lambda: model.weigh(*night_of), REPEATS)

    start = np.random.default_rng(CONFIG["seed"]).normal(size=len(sea.cell))
    for share, m in counts.items():
        by_patterns(
            share, lambda m=m: eigsh(sea.L, m, sigma=-1e-3 * (h / 25) ** 2, v0=start)
        )
    # so many patterns that only all of them at once are worth computing; the score does not know the nodes, one size is enough
    m = settings["patterns_99.9"]["count"]
    if m < len(sea.cell) < 2 * m:
        by_patterns(
            "99.9",
            lambda: tuple(part[..., :m] for part in np.linalg.eigh(sea.L.toarray())),
        )
    print(row, flush=True)
    return row


if __name__ == "__main__":
    settings = json.loads((model.HERE / "fits/settings.json").read_text())
    counts = {share: settings[f"patterns_{share}"]["count"] for share in ("95", "99")}
    night = model.nights()
    table = pd.DataFrame([one(h, night, settings, counts) for h in SPACINGS])
    table.to_csv(model.HERE / "fits/times.csv", index=False, float_format="%.6g")
