"""All five days with one summary: the maps, the water off California, and every pass of a satellite hidden once.

The table `U` of all readings is kept in single precision (a few GB), so a pass is hidden by taking its sums away.
"""

import json

import numpy as np
from model import (
    HERE,
    HOURS,
    SATELLITES,
    SEED,
    SMALL_PASS,
    Summary,
    averages,
    exact,
    fitted_settings,
    inverse,
    kernel,
    lattice,
    places,
    read_week,
    round_again,
)
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial import cKDTree

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STEP = np.array(
    CONFIG["step"]
)  # km, km, hours: about 0.4 of the reach and of the memory
FEW = np.array(CONFIG["few"])  # the decoupled summary's boxes for the error bar
MARGIN = CONFIG[
    "margin"
]  # a box is kept if a reading is closer to its centre than this share of the box, along each axis
CELL = CONFIG["cell"]  # km, of the maps
MAP_HOURS = np.arange(0, HOURS + 1, CONFIG["map_every"])
COAST = CONFIG[
    "coast"
]  # latitude and longitude of the water off California that is weighed
THINNED = CONFIG["thinned"]
SAMPLE = CONFIG["sample"]  # readings of a hidden pass that its mean is taken over
LONE, NEAR = (
    CONFIG["lone"],
    CONFIG["near"],
)  # for the nearest reading: 100 km count as much as three hours


def boxes(x, step):
    """The boxes that have readings, and their widths."""
    centres, width = lattice([-3300, -2100, 0], [3300, 2100, HOURS], step)
    apart, _ = cKDTree(x / width).query(centres / width, p=np.inf)
    return centres[apart < MARGIN], width


def table(q, x):
    out = np.empty((len(x), len(q.look)), "f4")
    for i in range(0, len(x), 4096):
        out[i : i + 4096] = q.at(x[i : i + 4096])
    return out


def by_block(U, function):
    """The sum of a function of the blocks of `U`, each in double precision, and of where it starts."""
    return sum(
        function(U[i : i + 20_000].astype(float), i) for i in range(0, len(U), 20_000)
    )


def gram(U):
    return by_block(U, lambda B, i: B.T @ B)


def sea(x):
    """The cells of the maps that have readings around them on some day: the sea."""
    axis = lambda a, b: np.arange(a + CELL / 2, b, CELL)
    cells = np.stack(np.meshgrid(axis(-3300, 3300), axis(-2100, 2100)), -1).reshape(
        -1, 2
    )
    return cells, cKDTree(x[:, :2]).query(cells)[0] < 0.6 * CELL


def score(residual, var):
    return dict(
        square=float((residual**2).sum()),
        inside=int((np.abs(residual) < 2 * np.sqrt(var)).sum()),
        n=len(residual),
    )


def total(rows):
    n = sum(r["n"] for r in rows)
    by = np.array([np.sqrt(r["square"] / r["n"]) for r in rows])
    rng = np.random.default_rng(SEED)
    squares, sizes = (np.array([r[key] for r in rows]) for key in ("square", "n"))
    draws = rng.integers(len(rows), size=(2000, len(rows)))
    spread = np.sqrt(squares[draws].sum(1) / sizes[draws].sum(1))
    return dict(
        rmse=float(np.sqrt(squares.sum() / n)),
        low=float(np.quantile(spread, 0.025)),
        high=float(np.quantile(spread, 0.975)),
        inside=sum(r["inside"] for r in rows) / n,
        by_pass=by.round(3).tolist(),
    )


def nearest(x, y, mine):
    """The baseline without a GP: the nearest reading of any other pass, in space and time, for each hidden one."""
    others = (np.abs(x[:, 2] - x[mine, 2].mean()) < NEAR + 1) & ~mine
    if others.sum() < 10:
        return score(y[mine], np.ones(mine.sum()))
    unit = np.array([LONE, LONE, NEAR])
    _, at = cKDTree(x[others] / unit).query(x[mine] / unit)
    return score(y[mine] - y[others][at], np.ones(mine.sum()))


if __name__ == "__main__":
    s, week = fitted_settings(), read_week()
    x, level = week.where, week.vapour.mean()
    y = week.vapour - level
    centres, width = boxes(x, STEP)
    few = boxes(x, FEW)
    said, saved, hidden, passes = (
        dict(N=len(y), level=level, width=width.tolist()),
        {},
        {},
        [],
    )
    order = [k for k in np.unique(week.orbit) if (week.orbit == k).sum() >= SMALL_PASS]
    cells, wet = sea(x)
    lat, lon = round_again(*cells.T)
    off = (
        wet
        & (lat > COAST[0][0])
        & (lat < COAST[0][1])
        & (lon > COAST[1][0])
        & (lon < COAST[1][1])
    )
    gigatonnes = off.sum() * CELL**2 * 1e6 / 1e12
    said.update(area=float(off.sum() * CELL**2), hours=MAP_HOURS.tolist())

    small = Summary(averages(*few), s)
    U_few = table(small, x)
    G_few = gram(U_few)
    for kind, look in (
        ("average", averages(centres, width)),
        ("place", places(centres)),
    ):
        q = Summary(look, s)
        U = table(q, x)
        G, b, lost = (
            gram(U),
            by_block(U, lambda B, i: B.T @ y[i : i + len(B)]),
            len(y) * s.size**2 - float(by_block(U, lambda B, i: (B**2).sum())),
        )
        m, L = q.best(G, b)
        spreads = dict(
            full=inverse(L), each=q.one_bar_each(G), each_white=q.one_bar_each_white(G)
        )
        said[kind] = dict(
            M=len(look),
            **{
                f"bound_{name}": float(q.bound(m, S, (G, b, lost), len(y), y @ y))
                for name, S in spreads.items()
            },
        )
        print(kind, said[kind], flush=True)
        if kind == "average":
            maps = [
                q.predict(np.c_[cells[wet], np.full(wet.sum(), h)], m, spreads["full"])
                for h in MAP_HOURS
            ]
            saved.update(
                cells=cells,
                wet=wet,
                off=off,
                mean=np.array([p[0] + level for p in maps], "f4"),
                sd=np.sqrt([p[1] for p in maps]).astype("f4"),
            )
        # the water off California, every two hours
        series = []
        for h in np.arange(0, HOURS + 1, 2):
            at = np.c_[cells[off], np.full(off.sum(), h)]
            here = q.at(at).mean(0)
            rest = kernel(at, at, s).mean() - here @ here
            series.append(
                [float(h), (here @ m + level) * gigatonnes]
                + [
                    np.sqrt(rest + here @ S @ here) * gigatonnes
                    for S in spreads.values()
                ]
            )
        said[kind]["water"] = np.array(series).round(4).tolist()

        # a pass is hidden by taking its sums away. `T = L_ZZ⁻¹` turns the whitened rows into those of u
        T = solve_triangular(q.root, np.eye(len(look)), lower=True)
        each, white = (
            np.einsum("ij,ij->j", T, q.precision(G) @ T),
            np.diag(q.precision(G)),
        )
        rows = {name: [] for name in spreads}
        for k in order:
            mine = week.orbit == k
            V = U[mine].astype(float)
            m_k, L_k = q.best(G - V.T @ V, b - V.T @ y[mine])
            VT = V @ T
            residual, seen = y[mine] - V @ m_k, s.size**2 - (V**2).sum(1) + s.noise**2
            half = solve_triangular(L_k, V.T, lower=True)
            rows["full"].append(score(residual, seen + (half**2).sum(0)))
            rows["each"].append(
                score(
                    residual,
                    seen + (VT**2 / (each - (VT**2).sum(0) / s.noise**2)).sum(1),
                )
            )
            rows["each_white"].append(
                score(
                    residual,
                    seen + (V**2 / (white - (V**2).sum(0) / s.noise**2)).sum(1),
                )
            )
            if kind == "average":
                # the mean of the pass, over a sample of its readings, and the error bar of that mean
                pick = np.random.default_rng([SEED, k]).choice(
                    mine.sum(), min(SAMPLE, mine.sum()), replace=False
                )
                at = x[mine][pick]
                rest = kernel(at, at, s).mean() - (V[pick].mean(0) ** 2).sum()
                bar = np.sqrt(
                    rest + (half[:, pick].mean(1) ** 2).sum() + s.noise**2 / len(pick)
                )
                name = SATELLITES[week.satellite[mine][0]]
                passes.append(
                    dict(
                        orbit=int(k),
                        satellite=name,
                        hour=float(x[mine, 2].mean()),
                        n=int(mine.sum()),
                        mean=float(residual[pick].mean()),
                        bar=float(bar),
                    )
                )
                W = U_few[mine].astype(float)
                L_few = cholesky(small.precision(G_few - W.T @ W), lower=True)
                rows.setdefault("decoupled", []).append(
                    score(
                        residual,
                        s.size**2
                        - (W**2).sum(1)
                        + s.noise**2
                        + (solve_triangular(L_few, W.T, lower=True) ** 2).sum(0),
                    )
                )
        hidden.update({f"{kind}_{name}": total(part) for name, part in rows.items()})
        for name in rows:
            print(
                kind,
                name,
                {a: b for a, b in hidden[f"{kind}_{name}"].items() if a != "by_pass"},
                flush=True,
            )
        del U

    # what most people would do: the exact GP on a few readings, and no GP at all
    pick = np.sort(np.random.default_rng(SEED).choice(len(y), THINNED, replace=False))
    A = kernel(x[pick], x[pick], s) + s.noise**2 * np.eye(THINNED)
    rows, near = [], []
    for k in order:
        mine = week.orbit == k
        keep = week.orbit[pick] != k
        L = cholesky(A[np.ix_(keep, keep)], lower=True)
        cross = solve_triangular(L, kernel(x[pick][keep], x[mine], s), lower=True)
        rows.append(
            score(
                y[mine] - cross.T @ solve_triangular(L, y[pick][keep], lower=True),
                s.size**2 - (cross**2).sum(0) + s.noise**2,
            )
        )
        near.append(nearest(x, y, mine))
    hidden.update(thinned=total(rows), nearest=total(near))
    said.update(hidden=hidden, passes=passes)
    print({k: round(v["rmse"], 3) for k, v in hidden.items()})
    e, bars = (
        np.array([p["mean"] for p in passes]),
        np.array([p["bar"] for p in passes]),
    )
    said["shared"] = float(np.sqrt(max((e**2 - bars**2).mean(), 0)))
    print(
        "mean of a pass: off by",
        np.sqrt((e**2).mean()),
        "bar",
        np.sqrt((bars**2).mean()),
        "shared",
        said["shared"],
    )
    print(
        {
            name: e[[p["satellite"] == name for p in passes]].mean().round(2)
            for name in SATELLITES
        }
    )
    (HERE / "fits/whole.json").write_text(json.dumps(said, indent=1))
    np.savez_compressed(HERE / "fits/whole.npz", **saved)
