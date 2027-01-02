"""The numbers of 35.4: the methane of 2019 by region, in every version of the inversion,
each judged by stations that it hasn't seen."""

from functools import cache

import numpy as np
from shelf import save
from scipy.stats import norm
from versions import CONFIG as RULES, NAMES, SOURCES, TRUST, VERSIONS, Readings

import inverse  # isort: skip
from beliefs import far  # isort: skip
from world import REGIONS, regions, unknowns  # isort: skip

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def companies(data):
    """Stations that stand near each other are hidden together: numbers of instruments."""
    e = np.load(inverse.HERE / "fits/eyes.npz")
    at = np.array(
        [
            [
                e[k][np.flatnonzero(e["flask_site"] == n)[0]]
                for k in ("flask_lat", "flask_lon")
            ]
            for n in data.names[1:]
        ]
    )
    near = far(at, at) < CONFIG["together"]
    for _ in range(4):
        near = near @ near
    return at, [list(1 + np.flatnonzero(row)) for row in np.unique(near, axis=0)]


@cache
def readings():
    return Readings()


def one_version(k):
    """A version with all readings, and with each company of stations hidden."""
    data = readings()
    v = VERSIONS[k]
    q, cov, r, _ = data.solve(v)
    found, spread = data.sources(v, q, cov)
    misses = []
    for group in companies(data)[1]:
        hq, hcov, hr, left = data.solve(v, without=group, first=r)
        # an instrument that nobody has seen is as good as the usual one
        others = [j for j in range(1, len(data.names)) if j not in group]
        usual = np.median(hr[others]) / TRUST["months"]
        for j in group:
            rows = data.rows[j]
            h = data.h[rows]
            # the mean of the station's year, whose months are wrong together
            mean = h.mean(0)
            sd = np.sqrt(mean @ hcov @ mean + usual * TRUST["months"] / len(rows))
            misses.append(
                [
                    j,
                    float(left[rows].mean()),
                    float(sd),
                    float(np.sqrt(np.mean(left[rows] ** 2))),
                ]
            )
    return dict(
        number=k,
        found=found.tolist(),
        spread=spread.tolist(),
        oh=q[SOURCES:][-data.extra :].tolist(),
        misses=misses,
    )


def bell(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / s / np.sqrt(2 * np.pi)


def stack(miss, sd):
    """Weights of the versions that make their mixture say the hidden stations' years
    best, each station once (Yao and others 2018)."""
    says = bell(miss, 0, sd)  # (version, station)
    w = np.full(len(says), 1 / len(says))
    for _ in range(CONFIG["rounds"]):
        part = w[:, None] * says
        w = (part / part.sum(0)).mean(1)
    return w


def mixed(weights, found, sd, rng):
    """The middle and the 90 % range of a mixture of bell curves."""
    k = rng.choice(len(weights), CONFIG["draws"], p=weights)
    return np.quantile(
        found[k] + sd[k] * rng.standard_normal(len(k)), [0.05, 0.5, 0.95]
    )


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    late = np.random.default_rng([CONFIG["seed"], 1])
    data = Readings()
    at, groups = companies(data)
    runs = run_jobs(one_version, [(k,) for k in range(len(VERSIONS))])
    found = np.array([r["found"] for r in runs])
    spread = np.array([r["spread"] for r in runs])
    order = np.argsort([m[0] for m in runs[0]["misses"]])
    misses = np.array([r["misses"] for r in runs])[:, order]  # (version, station, 4)
    miss, sd = misses[..., 1], misses[..., 2]
    even = np.full(len(VERSIONS), 1 / len(VERSIONS))
    # the versions whose OH another gas allows
    weaker = np.array([np.mean(r["oh"]) for r in runs])
    allowed = np.abs(weaker) < CONFIG["witness"]
    weights = dict(even=even, stacked=stack(miss, sd), allowed=allowed / allowed.sum())
    # other ways to listen to that gas: no version that is sure of OH, and a bell curve
    # in place of a wall
    free = allowed & np.array([v["oh"] > min(RULES["factors"]["oh"]) for v in VERSIONS])
    soft = bell(weaker, 0, CONFIG["witness"])
    rest = dict(free=free / free.sum(), soft=soft / soft.sum())
    jobs = unknowns()
    # sums that the page needs: regions, kinds, the world
    sums = {n: np.array([REGIONS[i] == n for _, i in jobs]) * 1.0 for n in REGIONS}
    sums |= {
        k: np.array([kind == k for kind, _ in jobs]) * 1.0 for k in ("rest", "wetlands")
    }
    sums["world"] = np.ones(len(jobs))
    own = next(k for k, v in enumerate(VERSIONS) if v == CONFIG["chapter"])
    budget = {}
    for n, a in sums.items():
        m, s = found @ a, np.sqrt(np.einsum("i,vij,j->v", a, spread, a))
        # how much of the scatter between versions each choice makes on its own
        effect = {}
        for f in NAMES:
            means = [
                m[[v[f] == x for v in VERSIONS]].mean() for x in RULES["factors"][f]
            ]
            effect[f] = dict(means=means, sd=float(np.std(means)))
        budget[n] = dict(
            found=m, sd=s, one=[m[own] - 1.645 * s[own], m[own], m[own] + 1.645 * s[own]],
            inside=float(np.sqrt(np.mean(s**2))), between=float(np.std(m)), effect=effect,
            maps=[float(data.maps[x][1].sum(1) @ a) for x in RULES["factors"]["maps"]],
            **{w: mixed(p, m, s, rng) for w, p in weights.items()},
            **{w: mixed(p, m, s, late) for w, p in rest.items()},
            inside_allowed=float(np.sqrt(np.mean(s[allowed] ** 2))), between_allowed=float(np.std(m[allowed])),
            means_allowed={f: [m[allowed & np.array([v[f] == x for v in VERSIONS])].mean() for x in RULES["factors"][f]] for f in NAMES},
        )  # fmt: skip
    inside = lambda p: np.array(
        [[np.sum(p * norm.cdf(miss[:, j] / sd[:, j])) for j in range(miss.shape[1])]]
    ).ravel()
    ranks = {w: inside(p) for w, p in weights.items()} | dict(
        one=norm.cdf(miss[own] / sd[own])
    )
    theirs = np.load(inverse.HERE / "data/others.npz")["every"].sum(0) / 1e9
    save(
        "one_planet",
        dict(
            factors=RULES["factors"], versions=[list(v.values()) for v in VERSIONS], own=own,
            weights=weights["stacked"], regions=REGIONS, map=regions(),
            budget=budget, sources=[[k, REGIONS[i]] for k, i in jobs],
            stations=dict(names=data.names[1:], at=at, groups=len(groups), miss=miss, sd=sd, monthly=misses[..., 3]),
            score=np.sqrt(np.mean(miss**2, 1)),
            holds={k: [float(np.mean(np.abs(r - 0.5) < v / 2)) for v in CONFIG["levels"]] for k, r in ranks.items()},
            levels=CONFIG["levels"],
            oh=weaker, allowed=allowed, free=int(free.sum()),
            others=[float(theirs[regions() == i].sum()) for i in range(len(REGIONS))],
        ),
    )  # fmt: skip


if __name__ == "__main__":
    main()
