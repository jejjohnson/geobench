"""The clock on a smaller table with more and more clouds: patch each hole, go through the mask, or take all pairs.

    pixi run dvc repro reports/gp-grid-holes/dvc.yaml:times

The table is drawn from the model, 60 days and 200 places of the bay, and the holes are where a smooth random field is
high, as clouds are. Every way gives the weights to the same tolerance. Run it alone: the seconds are this machine's.

Then the whole bay, through the mask: the weights, 64 possible springs, and one score with its slopes.

Writes `fits/times.csv` and `fits/times.json`.
"""

import csv
import json

import numpy as np
from model import HERE, Sheet, bay, centred, clock, distances, save
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DAYS, PLACES = CONFIG["days"], CONFIG["places"]
SHARES = CONFIG["shares"]
TOL, RANK = CONFIG["tol"], CONFIG["rank"]


class Pairs(Sheet):
    """The same readings, with their full matrix."""

    def prepare(self):
        row, col = np.nonzero(self.seen)
        self.full = self.k_t[np.ix_(row, row)] * self.k_s[np.ix_(col, col)]
        return super().prepare()

    def times(self, p):
        return self.full @ p + self.noise * p


def through(kind, table, apart, settings):
    sheet = kind(
        table, apart, settings, rank=min(RANK, int(np.isfinite(table).sum()) // 2)
    ).prepare()
    found = sheet.solve(sheet.y, tol=TOL)
    return found.x[:, 0], found.steps


def factor(table, apart, settings):
    sheet = Sheet(table, apart, settings)
    row, col = np.nonzero(sheet.seen)
    full = sheet.k_t[np.ix_(row, row)] * sheet.k_s[np.ix_(col, col)]
    full[np.diag_indices_from(full)] += sheet.noise
    return cho_solve(cho_factor(full, lower=True, overwrite_a=True), sheet.y), 0


def patch(table, apart, settings):
    """Two eigendecompositions for the full grid, one solve for every hole, and a matrix with a row for every hole."""
    sheet = Sheet(table, apart, settings)
    (l_t, q_t), (l_s, q_s) = np.linalg.eigh(sheet.k_t), np.linalg.eigh(sheet.k_s)
    shrink = 1 / (np.outer(l_t, l_s) + sheet.noise)

    def solve_grid(v):
        return q_t @ (shrink * (q_t.T @ v @ q_s)) @ q_s.T

    day, place = np.nonzero(~sheet.seen)
    among = np.empty((len(day), len(day)))
    for start in range(0, len(day), 200):
        some = slice(start, start + 200)
        # the solve of a unit table is an outer product before the division
        inner = q_t[day[some]][:, :, None] * q_s[place[some]][:, None, :] * shrink
        among[some] = (q_t @ inner @ q_s.T)[:, day, place]
    first = solve_grid(np.where(sheet.seen, np.nan_to_num(table), 0.0))
    fix = np.zeros_like(first)
    fix[day, place] = np.linalg.solve(among, first[day, place])
    return (first - solve_grid(fix))[sheet.seen], 0


def clouds(rng, apart):
    """A smooth random field over the days and places: high values are clouds."""
    k_t = np.exp(-np.abs(np.subtract.outer(np.arange(DAYS), np.arange(DAYS))) / 2.0)
    k_s = np.exp(-apart / 300)
    return (
        np.linalg.cholesky(k_t)
        @ rng.standard_normal((DAYS, PLACES))
        @ np.linalg.cholesky(k_s).T
    )


if __name__ == "__main__":
    settings = json.loads((HERE / "fits" / "settings.json").read_text())["settings"]
    rng = np.random.default_rng(CONFIG["seed"])
    full, km, _ = bay()
    # places next to each other, so that the small bay is a bay
    middle = km[np.argmin(np.hypot(*(km - np.median(km, 0)).T))]
    apart = distances(km[np.argsort(np.hypot(*(km - middle).T))[:PLACES]])
    whole = Sheet(np.zeros((DAYS, PLACES)), apart, settings)
    truth = (
        np.linalg.cholesky(whole.k_t)
        @ rng.standard_normal((DAYS, PLACES))
        @ np.linalg.cholesky(whole.k_s).T
    )
    table, field = (
        truth + settings["noise"] * rng.standard_normal(truth.shape),
        clouds(rng, apart),
    )
    ways = {
        "grid": lambda t: through(Sheet, t, apart, settings),
        "pairs": lambda t: through(Pairs, t, apart, settings),
        "factor": lambda t: factor(t, apart, settings),
        "patch": lambda t: patch(t, apart, settings),
    }
    rows = []
    for share in SHARES:
        holed = np.where(field > np.quantile(field, 1 - share), np.nan, table)
        found = {}
        for name, way in ways.items():
            seconds, (found[name], steps) = clock(lambda way=way: way(holed), 2)
            off = (
                np.abs(found[name] - found["grid"]).max() / np.abs(found["grid"]).max()
            )
            rows.append(
                {
                    "days": DAYS,
                    "places": PLACES,
                    "share": share,
                    "readings": int(np.isfinite(holed).sum()),
                    "way": name,
                    "seconds": f"{seconds:.4g}",
                    "steps": steps,
                    "off": f"{off:.1e}",
                }
            )
            print(rows[-1], flush=True)
    with open(HERE / "fits" / "times.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    sheet = Sheet(centred(full)[0], distances(km), settings, rank=300)
    ready, _ = clock(sheet.prepare)
    weights, found = clock(lambda: sheet.solve(sheet.y, tol=TOL), 2)
    draws, _ = clock(lambda: sheet.draws(64))
    score, _ = clock(
        lambda: (
            sheet.score(8, tol=TOL),
            sheet.slopes(["memory", "reach", "size", "noise"], 8, tol=TOL),
        )
    )
    out = {
        "prepare": ready,
        "weights": weights,
        "steps": found.steps,
        "draws_64": draws,
        "score_with_slopes_8_probes": score,
    }
    save("times.json", out)
    print(out)
