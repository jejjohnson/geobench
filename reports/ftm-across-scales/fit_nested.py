"""The numbers of tutorial 30.5: one leak in the Permian's real winds, carried by puffs, by
a coarse grid, and by puffs that hand their gas to the grid once they are wide enough."""

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from field import HEAVY, HERE, WIDE, width as grown  # finds chapter 29's folder
from scipy.special import ndtr
from wide import DEGREE, _at as between, read_wind

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SPAN = CONFIG["range"]
STEP = CONFIG["minutes"] * 60.0  # s
CELL = CONFIG["cell"] * DEGREE  # km, of a square grid
FINE = CONFIG["pixel"]


def width(age):
    """Half-width (km, one sigma) of a puff that is `age` seconds old."""
    return grown(age / 3600, CONFIG["gusts"], CONFIG["memory"], CONFIG["first"])


class Winds:
    """The real wind of some hours on a square grid of km around the leak, in km/s: the
    mixed layer's mean, as chapter 29 reads it."""

    def __init__(self, first):
        self.first = first
        self.wind, self.lat, self.lon = read_wind()
        self.y0, self.x0 = CONFIG["leak"]
        self.east = DEGREE * np.cos(np.radians(self.y0))

    def at(self, t, x, y):
        """The wind (km/s) at hour `t` and places (km east and north of the leak)."""
        lat, lon = self.y0 + y / DEGREE, self.x0 + x / self.east
        w = between(self.wind, self.lat, self.lon, lat, lon, self.first + t) / 1e3
        return w.real, w.imag


def edges(size):
    """The lines of a square grid (km), with the leak in a cell's middle."""
    half = CONFIG["half"]
    n = 2 * round(half / size) + 1
    return (np.arange(n + 1) - n / 2) * size


def share(at, s, lines):
    """How much of each puff lies between each two lines: nothing is lost inside."""
    return np.diff(ndtr((lines[None] - at[:, None]) / s[:, None]), axis=1)


def lay(x, y, s, mass, lines):
    """The gas of some puffs on a grid: t in each cell."""
    return (share(y, s, lines) * mass[:, None]).T @ share(x, s, lines)


def limited(q, c, axis):
    """Gas that crosses each inner wall in one step (a share `c` of the cell behind it),
    with a slope that never makes a new top: second order where the gas is smooth."""
    q = np.moveaxis(q, axis, 0)
    c = np.moveaxis(c, axis, 0)
    d = np.diff(q, axis=0)
    slope = np.zeros_like(q)
    both = d[1:] * d[:-1]
    slope[1:-1] = np.where(
        both > 0, 2 * both / np.where(both > 0, d[1:] + d[:-1], 1), 0
    )
    right = q[:-1] + 0.5 * (1 - c) * slope[:-1]
    left = q[1:] - 0.5 * (1 + c) * slope[1:]
    return np.moveaxis(np.where(c > 0, c * right, c * left), 0, axis)


def move(q, flux, axis):
    """Gas after it has crossed the walls. What crosses the outer rim is gone."""
    q = np.moveaxis(q.copy(), axis, 0)
    f = np.moveaxis(flux, axis, 0)
    q[:-1] -= f
    q[1:] += f
    return np.moveaxis(q, 0, axis)


def run(winds, hand, rate=1.0):
    """One t/h for a day. `hand` is how wide a puff is, in cells, when the grid takes it:
    0 puts the gas in the leak's cell at once, infinity leaves all of it to the puffs.
    Gives the puffs that are left, the grid's gas (t) and the count of moves of puffs."""
    lines = edges(CELL)
    mid = 0.5 * (lines[1:] + lines[:-1])
    grid = np.zeros((len(mid), len(mid)))
    x = y = born = np.zeros(0)
    steps, moves = round(CONFIG["hours"] * 3600 / STEP), 0
    each = rate * STEP / 3600
    spread = (CONFIG["gusts"] ** 2 * CONFIG["memory"] * 3600 / 1e6) * STEP / CELL**2
    wall = lines[1:-1]
    yy, xx = np.meshgrid(mid, wall, indexing="ij")
    for k in range(steps):
        t = k * STEP / 3600
        # the grid: wind across its walls, then the gusts that it can't see
        if hand < np.inf:
            u = winds.at(t, xx.ravel(), yy.ravel())[0].reshape(xx.shape) * STEP / CELL
            v = (
                winds.at(t, yy.T.ravel(), xx.T.ravel())[1].reshape(xx.T.shape)
                * STEP
                / CELL
            )
            for axis, c in ((1, u), (0, v)) if k % 2 else ((0, v), (1, u)):
                grid = move(grid, limited(grid, c, axis), axis)
                grid = move(grid, -spread * np.diff(grid, axis=axis), axis)
        # the puffs: one new one, and all go with the wind at their middle
        x, y, born = np.r_[x, 0.0], np.r_[y, 0.0], np.r_[born, t * 3600]
        u, v = winds.at(t, x, y)
        u, v = winds.at(t + STEP / 7200, x + 0.5 * STEP * u, y + 0.5 * STEP * v)
        x, y = x + STEP * u, y + STEP * v
        moves += len(x)
        s = width((k + 1) * STEP - born)
        gone = s >= hand * CELL
        if gone.any():
            grid += lay(x[gone], y[gone], s[gone], np.full(gone.sum(), each), lines)
            x, y, born = x[~gone], y[~gone], born[~gone]
    s = width(steps * STEP - born)
    return (x, y, s, np.full(len(x), each)), grid, moves


def picture(puffs, grid):
    """Gas in the satellite's pixels, t in each: puffs as they are, grid cells spread
    evenly over the pixels they cover, by area."""
    fine, lines = edges(FINE), edges(CELL)
    over = np.clip(np.minimum(fine[1:, None], lines[None, 1:]) - np.maximum(fine[:-1, None], lines[None, :-1]), 0, None) / CELL  # fmt: skip
    out = over @ grid @ over.T
    return out + lay(*puffs, fine) if len(puffs[0]) else out


def ppb(mass):
    """t of methane in a pixel as ppb of all the air above it."""
    return mass * 1e3 / (FINE * 1e3) ** 2 / HEAVY


def one(hour):
    """One afternoon after a day of leaking: every way of carrying the gas, against puffs
    alone."""
    mid = 0.5 * (edges(FINE)[1:] + edges(FINE)[:-1])
    away = np.hypot(mid[None], mid[:, None])
    near, far = away < CONFIG["near"], away >= CONFIG["near"]
    winds = Winds(hour - CONFIG["hours"])
    puffs, grid, moves = run(winds, np.inf)
    truth, cells = ppb(picture(puffs, grid)), lay(*puffs, edges(CELL))
    out = dict(truth=truth, moves=[moves], rows=[])
    noise = np.random.default_rng([CONFIG["seed"], hour]).normal(size=truth.shape)
    see = truth * CONFIG["leak_rate"] + noise * CONFIG["noise"]
    for hand in CONFIG["hand"]:
        puffs, grid, moves = run(winds, hand)
        out["moves"].append(moves)
        got = ppb(picture(puffs, grid))
        row = dict(mass=float(got.sum() / truth.sum()), left=len(puffs[0]), top=float(got.max() / truth.max()))  # fmt: skip
        for name, where in (("near", near), ("far", far)):
            row[name] = float(np.sqrt(((got - truth)[where] ** 2).sum() / (truth[where] ** 2).sum()))  # fmt: skip
        got_cells = grid + (lay(*puffs, edges(CELL)) if len(puffs[0]) else 0)
        row["cells"] = float(
            np.sqrt(((got_cells - cells) ** 2).sum() / (cells**2).sum())
        )
        row["rate"] = float((got * see)[near].sum() / (got[near] ** 2).sum())
        out["rows"].append(row)
        out[f"map_{hand}"] = got
    # the same gas laid on the cells only now: what the cells alone do, without any smearing
    laid = ppb(picture(((),) * 4, cells))
    out["laid"] = dict(
        top=float(laid.max() / truth.max()),
        near=float(
            np.sqrt(((laid - truth)[near] ** 2).sum() / (truth[near] ** 2).sum())
        ),
    )
    out["own"] = float((truth * see)[near].sum() / (truth[near] ** 2).sum())
    return out


if __name__ == "__main__":
    mid = 0.5 * (edges(FINE)[1:] + edges(FINE)[:-1])
    hours = CONFIG["hour"] + 24 * np.linspace(*CONFIG["span"], CONFIG["days"]).astype(
        int
    )
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        runs = list(pool.map(one, hours))
    table = []
    for k, hand in enumerate(CONFIG["hand"]):
        rows = [r["rows"][k] for r in runs]
        table.append(dict(hand=hand) | {key: np.quantile([r[key] for r in rows], SPAN).tolist() for key in rows[0]})  # fmt: skip
        table[-1]["moves"] = float(np.mean([r["moves"][k + 1] for r in runs]))
    shown = CONFIG["shown"]
    keep = np.abs(mid) < CONFIG["window"]
    maps = {str(h): runs[shown][f"map_{h}"][np.ix_(keep, keep)].round(3).tolist() for h in CONFIG["hand"]}  # fmt: skip
    maps["truth"] = runs[shown]["truth"][np.ix_(keep, keep)].round(3).tolist()
    ages = np.array(CONFIG["ages"])
    numbers = dict(
        table=table, days=len(runs), cell=CELL, pixel=FINE,
        alone=dict(moves=float(np.mean([r["moves"][0] for r in runs])), rate=np.quantile([r["own"] for r in runs], SPAN).tolist()),
        rates=[[r["rows"][0]["rate"], r["rows"][CONFIG["hand"].index(CONFIG["best"])]["rate"]] for r in runs],
        width=[ages.tolist(), width(ages * 3600).tolist()],
        top=np.quantile([r["truth"].max() for r in runs], SPAN).tolist(),
        laid={k: np.quantile([r["laid"][k] for r in runs], SPAN).tolist() for k in ("top", "near")},
        planet=float(1e3 / (CONFIG["planet"][0] * DEGREE * CONFIG["planet"][1] * DEGREE * np.cos(np.radians(CONFIG["leak"][0])) * 1e6) / WIDE["ppb"]),
        other=[ages.tolist(), grown(ages, first=CONFIG["first"]).tolist()],  # with chapter 29's gusts
        maps=maps, at=mid[keep].tolist(), day=int(hours[shown]),
    )  # fmt: skip
    (HERE / "fits/nested.json").write_text(json.dumps(numbers))
