"""The test of tutorial 13.1 on made-up networks whose field we know: does it matter that neighbours share their storms?"""

import json

import numpy as np
from fields import HERE, ball, draw, learn, matern, sheet
from fit_location import ONE, told
from network import made_up
from rain import stations, votes_of
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


class Storms:
    """Takes the place of a random generator in `made_up`: numbers between 0 and 1 that are alike at neighbours in the same year."""

    def __init__(self, X, reach, rng):
        rank, km = reach
        away = np.linalg.norm(X[:, None] - X, axis=-1)
        # the correlation of normal numbers whose ranks have the correlation that we saw
        alike = 2 * np.sin(np.pi * rank / 6) * np.exp(-away / km)
        np.fill_diagonal(alike, 1.0)
        self.root, self.rng = np.linalg.cholesky(alike), rng

    def random(self, shape):
        return norm.cdf(self.root @ self.rng.standard_normal(shape))


if __name__ == "__main__":
    where, _, y = stations()
    fit = json.loads((HERE / "fits/location.json").read_text())
    size, length, own = (fit["votes"][k][0][0] for k in ("size", "length", "own"))
    centre = np.array(fit["common"])[:, 0]
    cells = np.genfromtxt(HERE / "data/iberia_cells.csv", delimiter=",", names=True)
    cells = cells[:: CONFIG["every"]]
    X, C = ball(where.lat, where.lon), ball(cells["lat"], cells["lon"])
    both = np.r_[X, C]
    K = np.asarray(matern(size, length, both, both)) + 1e-9 * np.eye(len(both))
    root = np.linalg.cholesky(K)
    out = {}
    for name in ("alone", "shared"):
        rows = []
        for i in range(CONFIG["networks"]):
            rng = np.random.default_rng([CONFIG["seed"], i])
            f = centre[0] + root @ rng.standard_normal(len(both))
            v = np.tile(centre, (len(X), 1))
            v[:, 0] = f[: len(X)] + own * rng.standard_normal(len(X))
            source = rng if name == "alone" else Storms(X, fit["storms"]["reach"], rng)
            made = made_up(v, y, source)
            one = learn(votes_of(made, i), X, sheet("rain", ONE), last=CONFIG["last"], seed=i)
            middle, low, high = told(draw(one, C, own=False, seed=CONFIG["seed"])[..., 0]).T
            truth = f[len(X) :]
            dials = one.told()
            rows.append(
                dict(
                    held=float(((low <= truth) & (truth <= high)).mean()),
                    off=float(np.sqrt(((middle - truth) ** 2).mean())),
                    wide=float((high - low).mean()),
                    length=dials["length"][0],
                    size=dials["size"][0],
                    own=dials["own"][0],
                )
            )
        out[name] = rows
        short = {k: np.mean([r[k] for r in rows]) for k in ("held", "off", "wide")}
        inside = {
            k: int(sum(r[k][1] <= t <= r[k][2] for r in rows))
            for k, t in (("length", length), ("size", size), ("own", own))
        }
        middles = {k: float(np.median([r[k][0] for r in rows])) for k in inside}
        print(name, short, inside, middles, flush=True)
    (HERE / "fits/storms.json").write_text(json.dumps(out | dict(truth=dict(size=size, length=length, own=own))))
