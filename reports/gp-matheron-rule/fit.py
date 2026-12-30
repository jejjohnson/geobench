"""The Samoan Passage from six crossings: the settings, 1,000 possible sea floors, and what they cost."""

import json
import time

import numpy as np
from model import (
    HERE,
    LOW,
    NX,
    NY,
    SEEN,
    SMOOTH,
    Rule,
    between,
    fit,
    floor,
    readings,
    sill,
    steps,
)

from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DRAWS, SEED = CONFIG["draws"], CONFIG["seed"]
SOME = np.arange(
    0, NX * NY, CONFIG["every"]
)  # 312 places, for the comparison with the dense posterior
SIZES = CONFIG["sizes"]


def summary(sills):
    low, middle, high = np.percentile(sills, [2.5, 50, 97.5])
    return dict(
        low=low, middle=middle, high=high, mean=np.mean(sills), sd=np.std(sills, ddof=1)
    )


def rough(depth):
    """The typical step in depth between neighbours from west to east, m."""
    return float(np.std(np.diff(depth, axis=1)))


def against_dense(rule, y, rng):
    """The mean and the spread of the samples at some places, against K - K_*X A⁻¹ K_*Xᵀ."""
    theta = rule.theta
    C = rule.cross(SOME)
    A = theta["size"] ** 2 * matern(
        between(SEEN, SEEN, rule.step), theta["reach"], rule.nu
    ) + theta["noise"] ** 2 * np.eye(len(y))
    G = np.linalg.solve(A, C.T).T
    mean, S = (
        G @ y,
        theta["size"] ** 2
        * matern(between(SOME, SOME, rule.step), theta["reach"], rule.nu)
        - G @ C.T,
    )
    sd = np.sqrt(np.diag(S))
    f = np.stack([rule.sample(y, rng).ravel()[SOME] for _ in range(max(SIZES))])
    alike = S / np.outer(sd, sd)
    rms = lambda v: float(np.sqrt(np.mean(v**2)))
    return [
        dict(
            samples=n,
            mean=rms((f[:n].mean(axis=0) - mean) / sd),
            spread=rms(f[:n].std(axis=0, ddof=1) / sd - 1),
            correlation=rms(np.corrcoef(f[:n].T) - alike),
        )
        for n in SIZES
    ]


def dense_time(rule, rng):
    """Seconds to build and factor the posterior covariance of the whole map, and to draw from it."""
    start, places, theta = time.perf_counter(), np.arange(NX * NY), rule.theta
    C = rule.cross(places)
    A = C[SEEN] + theta["noise"] ** 2 * np.eye(len(SEEN))
    half = np.linalg.solve(np.linalg.cholesky(A), C.T)
    S = np.empty((len(places), len(places)))
    for part in np.array_split(
        places, 24
    ):  # in rows, so that only one large matrix is held
        S[part] = theta["size"] ** 2 * matern(
            between(part, places, rule.step), theta["reach"], rule.nu
        )
    S -= half.T @ half
    S[np.diag_indices(len(S))] += 1e-6 * theta["size"] ** 2
    L = np.linalg.cholesky(S)
    once = time.perf_counter() - start
    L @ rng.normal(size=(len(L), DRAWS))
    return once, time.perf_counter() - start


if __name__ == "__main__":
    data = floor()
    depth, step = data["depth"][0], steps(data["south"][0])
    y, mean = readings(depth)
    settings = {}
    for name, nu in SMOOTH.items():
        theta, value, bars = fit(y, step, nu)
        settings[name] = dict(theta, score=value, bars=bars)
    theta = {k: settings["3/2"][k] for k in LOW}
    rule = Rule(theta, step)
    rng = np.random.default_rng(SEED)
    best = mean + rule.best(y)
    places, sills, eight = np.zeros((NY, NX), int), [], []
    for i in range(DRAWS):
        f = mean + rule.sample(y, rng)
        value, place = sill(f)
        sills.append(value)
        places[place] += 1
        if i < 8:
            eight.append(f)
    bars = rule.bars()
    alone = [sill(best + bars * rng.normal(size=best.shape))[0] for _ in range(DRAWS)]
    truth, there = sill(depth)
    start = time.perf_counter()
    again = Rule(theta, step)
    for _ in range(DRAWS):
        again.sample(y, rng)
    ours = time.perf_counter() - start
    once, dense = dense_time(rule, rng)
    out = dict(
        settings=settings, mean=mean, lost=rule.lost, torus=rule.torus, truth=dict(depth=truth, place=there), best=dict(zip(("depth", "place"), sill(best))),
        rule=summary(sills), alone=summary(alone), dense=against_dense(rule, y, rng), seconds=dict(rule=ours, factor=once, dense=dense),
        error=dict(best=float(np.sqrt(np.mean((best - depth) ** 2))), bar=float(np.sqrt(np.mean(bars**2))), inside=float(np.mean(np.abs(best - depth) < 2 * bars))),
        rough=dict(real=rough(depth), best=rough(best), rule=float(np.mean([rough(f) for f in eight]))),
    )  # fmt: skip
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/passage.json").write_text(json.dumps(out, indent=1) + "\n")
    np.savez_compressed(
        HERE / "fits/passage.npz",
        best=best.astype(np.float32),
        bars=bars.astype(np.float32),
        sills=np.array(sills),
        alone=np.array(alone),
        places=places,
    )
    print(json.dumps(out, indent=1))
