"""The inversion of chapter 33 in every version that somebody could defend: other maps,
another satellite product, another trust. Sums over the readings are made once, so that a
version takes a few small matrices."""

import sys
from itertools import product

import numpy as np
from shelf import REPORTS

from geobench.tutorials.settings import read_settings


sys.path.insert(0, str(REPORTS / "ftm-invert-the-planet"))

import inverse
import truth
import trust
from run_responses import CONFIG as RUNS
from world import prior, unknowns


CONFIG = read_settings(__file__)
TRUST, BELIEFS = trust.CONFIG, inverse.BELIEFS
FACTORS = CONFIG["factors"]
NAMES = list(FACTORS)
VERSIONS = [dict(zip(NAMES, v, strict=True)) for v in product(*FACTORS.values())]
SOURCES = len(unknowns()) * 12


class Readings:
    """All measurements of 2019 as sums for each instrument: the satellite, and every
    station. `gram[k]` is the sum of h hᵀ over the readings of instrument k, and so on."""

    def __init__(self):
        runs = inverse.responses()
        keep = lambda p: p.take(~np.isin(p.site, TRUST["leave_out"]))
        both = [keep(inverse.problem(runs, s)) for s in FACTORS["satellite"]]
        p = both[0]
        weak = [n for n, k in enumerate(runs["names"]) if k.startswith("oh")]
        oh = np.hstack([runs["others_low"][weak], runs["others_flasks"][weak]]).T
        oh = (oh / (100 * RUNS["weaker"]))[inverse.seen(runs, p)]  # for one per cent
        self.h = np.hstack([p.h, oh])
        self.names = ["satellite", *np.unique(p.site[~p.sat])]
        self.of = np.array(
            [
                0 if s else self.names.index(n)
                for s, n in zip(p.sat, p.site, strict=True)
            ]
        )
        self.rows = [np.flatnonzero(self.of == k) for k in range(len(self.names))]
        # what other maps would add to each reading, and to the sources
        rival = truth.known_world(runs, p, noise=False)
        clean = rival["y"] - p.h[:, SOURCES:] @ rival["some"]
        self.maps = dict(
            ours=(0 * clean, prior()), others=(clean, prior() + rival["q"])
        )
        self.y = {
            (m, s): q.y - self.maps[m][0]
            for s, q in zip(FACTORS["satellite"], both, strict=True)
            for m in FACTORS["maps"]
        }
        self.gram = np.stack([self.h[r].T @ self.h[r] for r in self.rows])
        self.cross = {
            k: np.stack([self.h[r].T @ y[r] for r in self.rows])
            for k, y in self.y.items()
        }
        self.b = p.b
        self.month = p.month
        self.extra = len(weak)

    def belief(self, v):
        """The prior covariance of a version."""
        size, extra = len(self.b), self.extra
        b = np.zeros((size + extra,) * 2)
        b[:size, :size] = self.b
        b[:SOURCES, :SOURCES] *= v["spread"] ** 2
        shared = v["oh"]
        b[size:, size:] = shared**2 + min(shared, CONFIG["own"]) ** 2 * np.eye(extra)
        return b

    def solve(self, v, without=(), first=None):
        """The closed answer of a version, its covariance, and each instrument's variance
        for one reading. What is in `without` has no say in any of them. `first` are
        variances to start from, which saves a round."""
        y, cross = (x[v["maps"], v["satellite"]] for x in (self.y, self.cross))
        inverse_b = np.linalg.inv(self.belief(v))
        some = [k for k in range(len(self.names)) if k not in without]
        usual = np.full(len(self.names), CONFIG["start"] ** 2 * v["crowd"])
        r = usual if first is None else first.copy()
        for _ in range(CONFIG["rounds"] - (first is not None)):
            cov = np.linalg.inv(
                inverse_b + np.tensordot(1 / r[some], self.gram[some], 1)
            )
            q = cov @ (cross[some] / r[some, None]).sum(0)
            left = y - self.h @ q
            r[0] = np.mean(left[self.rows[0]] ** 2) * v["crowd"]
            for k in some[1:]:
                r[k] = (
                    max(np.mean(left[self.rows[k]] ** 2), TRUST["ground"])
                    * TRUST["months"]
                )
        return q, cov, r, left

    def sources(self, v, q, cov):
        """The year of each source   [Tg], and the covariance."""
        a = np.hstack(
            [
                np.kron(np.eye(SOURCES // 12), np.ones(12)),
                np.zeros((SOURCES // 12, len(q) - SOURCES)),
            ]
        )
        return self.maps[v["maps"]][1].sum(1) + a @ q, a @ cov @ a.T
