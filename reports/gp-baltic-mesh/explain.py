"""What the figures of the steps show, computed with the first guesses: how large a triangle may be, and what an edge does.

    pixi run dvc repro reports/gp-baltic-mesh/dvc.yaml:explain

Writes `fits/explain.json`:

- `patch`: a row per mesh of a square south of Gotland, compared with the exact Matérn on the casts of 2014. The rows
  are means over meshes that are shifted a little;
- `matern`, the exact correlation in the same bins of distance as the `kernel` of each row;
- `side`, `corner`: the prior's standard deviation from the end of a square mesh inwards, every 10 km;
- `sources`: the correlation of the place with every node of the 20 km mesh, and `row`, the nodes that one row of the
  precision holds;
- `sizes`: nodes, triangles and entries of the four meshes of the sea, and what the casts add.

and `fits/explain.npz`: the prior's standard deviation at every node (`spread`), and the correlations (`from_<place>`).
"""

import model
import numpy as np
from model import matern
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


PATCH = CONFIG["patch"]  # a calm part of the sea
SEED = CONFIG["seed"]
PLACES = CONFIG["places"]  # km
BINS = np.arange(*CONFIG["bins"])  # km
GRID = CONFIG["grid"]  # places a side, for the maps of the patch


def binned(correlation, distance):
    which = np.digitize(distance, BINS) - 1
    return [
        float(correlation[which == i].mean()) if (which == i).any() else None
        for i in range(len(BINS) - 1)
    ]


def apart(a, b):
    return np.linalg.norm(a[:, None] - b[None], axis=2)


class Exact:
    """The GP that we mean, on the casts of the patch."""

    def __init__(self):
        places, salt, day = model.casts()
        self.reach, self.size, self.noise = (
            PATCH[name] for name in ("range", "size", "noise")
        )
        year = (day.astype("timedelta64[D]") + np.datetime64("1770-01-01")).astype(
            "datetime64[Y]"
        ).astype(int) + 1970
        rows = np.flatnonzero(
            (year == PATCH["year"])
            & (np.abs(places - PATCH["middle"]) < PATCH["half"]).all(1)
        )
        rows = rows[
            np.unique(places[rows].round(), axis=0, return_index=True)[1]
        ]  # one cast per km
        rows = np.random.default_rng(SEED).permutation(rows)[: PATCH["most"]]
        self.x, self.y = places[rows], salt[rows] - salt[rows].mean()
        axes = (
            np.linspace(low, high, GRID)
            for low, high in zip(self.x.min(0), self.x.max(0), strict=True)
        )
        self.map = np.stack([part.ravel() for part in np.meshgrid(*axes)], 1)
        self.K = self.size**2 * matern(apart(self.x, self.x), self.reach)
        self.A = self.K + self.noise**2 * np.eye(len(self.y))
        self.logdet, self.mean, self.sd = self.predict(
            self.A,
            self.size**2 * matern(apart(self.map, self.x), self.reach),
            self.size**2,
        )

    def predict(self, A, across, variance):
        chol = cho_factor(A, lower=True)
        left = cho_solve(chol, across.T)
        return (
            2 * np.log(np.diag(chol[0])).sum(),
            left.T @ self.y,
            np.sqrt(variance - (across * left.T).sum(1)),
        )

    def against(self, mesh):
        """KL in nats, and the root mean squares of what the map and its error bars are off by."""
        lu = model.factor(model.precision(mesh, self.reach, self.size))
        H, M = model.reads(mesh, self.x), model.reads(mesh, self.map)
        nodes = lu.solve(H.T.toarray())
        K = H @ nodes
        A = K + self.noise**2 * np.eye(len(self.y))
        logdet, mean, sd = self.predict(A, M @ nodes, model.spread(lu, M) ** 2)
        kl = 0.5 * (
            np.trace(np.linalg.solve(A, self.A)) - len(self.y) + logdet - self.logdet
        )
        shown = K / self.size**2
        return dict(edge=mesh.edge, nodes=len(mesh.nodes), kl=kl, mean=np.mean((mean - self.mean) ** 2), sd=np.mean((sd - self.sd) ** 2),
                    low=np.diag(shown).min(), high=np.diag(shown).max(), kernel=binned(shown, apart(self.x, self.x)))  # fmt: skip


def patch(exact):
    with np.load(model.HERE / "data/meshes.npz") as file:
        names = [name[2:] for name in file if name.startswith("v_patch")]
    rows = {}
    for name in names:
        rows.setdefault(tuple(name.split("_")[1:3]), []).append(
            exact.against(model.mesh(name))
        )
    table = []
    for (edge, extra), found in rows.items():
        row = {
            key: float(np.mean([one[key] for one in found]))
            for key in found[0]
            if key != "kernel"
        }
        row |= dict(mean=np.sqrt(row["mean"]), sd=np.sqrt(row["sd"]))
        columns = zip(*(one["kernel"] for one in found), strict=True)
        row["kernel"] = [
            None if None in column else float(np.mean(column)) for column in columns
        ]
        table.append(
            dict(longest=int(edge), extra=float(extra), meshes=len(found)) | row
        )
        print(
            {key: value for key, value in table[-1].items() if key != "kernel"},
            flush=True,
        )
    return table


def edge(reach):
    square = model.mesh("square")
    lu, steps = (
        model.factor(model.precision(square, reach, 1.0)),
        np.arange(0, 460, 10.0) + 0.01,
    )
    lines = dict(
        side=np.stack([steps, 0 * steps + 450], 1), corner=np.stack([steps, steps], 1)
    )
    return {
        name: model.spread(lu, model.reads(square, line)).tolist()
        for name, line in lines.items()
    }


def sea(reach):
    mesh = model.mesh("20")
    Q = model.precision(mesh, reach, 1.0)
    lu = model.factor(Q)
    spread = model.spread(lu)
    sources, held = {}, {}
    for name, place in PLACES.items():
        i = int(np.argmin(np.linalg.norm(mesh.nodes - place, axis=1)))
        one = np.zeros(len(spread))
        one[i] = 1
        held[f"from_{name}"] = lu.solve(one) / spread / spread[i]
        sources[name] = i
    row = Q[:, [sources["gotland"]]].tocoo()
    row = dict(
        nodes=row.coords[0].tolist(),
        weights=(row.data / Q[sources["gotland"], sources["gotland"]]).tolist(),
    )
    between = {}
    for a, b in (("kattegat", "kalmar"), ("riga", "finland"), ("bothnia", "finland")):
        far = float(np.linalg.norm(mesh.nodes[sources[a]] - mesh.nodes[sources[b]]))
        between[f"{a} - {b}"] = dict(
            km=far,
            straight=float(matern(far, reach)),
            water=float(held[f"from_{a}"][sources[b]]),
        )
    return dict(sources=sources, row=row, between=between), dict(held, spread=spread)


def sizes():
    places, salt, _ = model.casts()
    found = {}
    for name in ("40", "20", "12", "6"):
        mesh = model.mesh(name)
        Q, H = model.precision(mesh, *model.FIRST_GUESS[:2]), model.reads(mesh, places)
        after = (Q + H.T @ H).tocsc()
        held = (
            np.unique(np.sort(H.indices.reshape(-1, 3), 1), axis=0)
            if (np.diff(H.indptr) == 3).all()
            else ()
        )
        found[name] = dict(nodes=len(mesh.nodes), triangles=len(mesh.corners), edge=mesh.edge, entries=int(Q.nnz), after=int(after.nnz),
                           in_factor=int(model.factor(after).L.nnz), with_casts=len(held))  # fmt: skip
        print(name, found[name], flush=True)
    grid = np.unique(places.round(1), axis=0)
    return found, dict(
        casts=len(salt),
        places=len(grid),
        low=salt.min(),
        high=salt.max(),
        mean=salt.mean(),
        sd=salt.std(),
    )


if __name__ == "__main__":
    exact = Exact()
    seas, held = sea(model.FIRST_GUESS[0])
    found, facts = sizes()
    summary = dict(casts=len(exact.y), sd=float(exact.sd.mean()), settings=PATCH)
    table = dict(facts=facts, patch=patch(exact), on_the_patch=summary, matern=binned(exact.K / exact.size**2, apart(exact.x, exact.x)),
                 **edge(model.FIRST_GUESS[0]), **seas, sizes=found, spread=np.percentile(held["spread"], (5, 50, 95, 100)).tolist())  # fmt: skip
    model.save("explain.json", table)
    np.savez_compressed(
        model.HERE / "fits/explain.npz",
        **{name: part.astype(np.float32) for name, part in held.items()},
    )
