"""Tutorial 12.3: the covariance of the ground from few pixels, three ways to repair it, and
what each does on a real desert and on a made one that is a single bell curve."""

import jax.numpy as jnp
import numpy as np
from ground import Desert, learn, noise_of, save
from radtrax.retrieval.matched_filter import (
    estimate_cov_empirical,
    estimate_cov_lowrank,
    estimate_cov_shrunk,
    score_std,
)
from sklearn.covariance import ledoit_wolf, shrunk_covariance

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def matrix(operator):
    return np.asarray(operator.as_matrix())


class Judge:
    """What a filter made from an estimated covariance really hears on the ground whose
    covariance is `truth`, over the least that any filter hears; and what it believes."""

    def __init__(self, truth, target):
        self.truth, self.target = matrix(truth), target
        self.best = float(score_std(truth, jnp.asarray(target)))

    def __call__(self, estimate):
        w = np.linalg.solve(estimate, self.target)
        real = noise_of(w, self.truth, self.target)
        return real / self.best, float((w @ self.target) ** -0.5 / self.best)


def repairs(sample, floor, rank):
    """The covariance of a few pixels in five ways."""
    cube, mean = sample[None], sample.mean(0)
    # what is left beyond the patterns that are kept, a pattern's share of it
    rest = float(np.linalg.eigvalsh(np.cov(sample.T))[:-rank].mean())
    out = {
        "shrunk": matrix(estimate_cov_shrunk(cube, mean)),
        "low rank": matrix(estimate_cov_lowrank(cube, mean, rank=rank, tikhonov=floor)),
        "low rank, floor from the rest": matrix(
            estimate_cov_lowrank(cube, mean, rank=rank, tikhonov=rest)
        ),
    }
    plain = matrix(estimate_cov_empirical(cube, mean))
    if len(sample) > sample.shape[1] + 1:
        out["plain"] = plain
    out["noise added"] = plain + floor * np.eye(len(plain))
    return out


if __name__ == "__main__":
    d = Desert()
    rng = np.random.default_rng(CONFIG["seed"])
    ground = np.log(d.light[d.clean])
    mean, operator = learn(ground)
    truth = matrix(operator)
    judge = Judge(operator, d.faint)
    bands = len(truth)
    # the noise of the instrument in ln(light)
    relative = d.noise / d.light[d.clean].mean(0)
    floor = float(np.mean(relative**2))
    half = np.linalg.cholesky(truth)

    def draw(world, count):
        if world == "desert":
            return ground[rng.integers(0, len(ground), count)]
        return mean + rng.standard_normal((count, bands)) @ half.T

    few = {}
    for world in ("desert", "bell"):
        few[world] = []
        for count in CONFIG["pixels"]:
            runs = {}
            for _ in range(CONFIG["repeats"]):
                for name, estimate in repairs(
                    draw(world, count), floor, CONFIG["rank"]
                ).items():
                    runs.setdefault(name, []).append(judge(estimate))
            few[world].append(
                {
                    name: np.quantile(np.array(v), [0.5, 0.1, 0.9], axis=0).T.tolist()
                    for name, v in runs.items()
                }
            )
    # Reed, Mallett and Brennan (1974): the noise that the bell curve expects
    theory = [
        float(np.sqrt((n + 1) / (n + 2 - bands))) if n > bands else None
        for n in CONFIG["pixels"]
    ]

    # how hard to pull towards the simple shape, and how many patterns to keep
    low, high, steps = CONFIG["pulls"]
    pulls = np.geomspace(low, high, steps)
    sweep, ranks, picked = {}, {}, {}
    for count in CONFIG["slow"]:
        by_pull, by_rank, theirs = [], [], []
        for _ in range(CONFIG["repeats"]):
            sample = draw("desert", count)
            s = np.cov(sample.T, bias=True)
            by_pull.append([judge(shrunk_covariance(s, g))[0] for g in pulls])
            theirs.append(float(ledoit_wolf(sample)[1]))
            by_rank.append(
                [
                    judge(
                        matrix(
                            estimate_cov_lowrank(
                                sample[None], sample.mean(0), rank=r, tikhonov=floor
                            )
                        )
                    )[0]
                    for r in CONFIG["ranks"]
                ]
            )
        sweep[str(count)] = np.median(by_pull, 0).tolist()
        ranks[str(count)] = np.median(by_rank, 0).tolist()
        picked[str(count)] = float(np.median(theirs))

    # the same crop, from filters that know so many pixels
    sample = draw("desert", CONFIG["maps"])
    view = d.crop(np.log(d.light))
    maps, says = {}, {}
    for name, estimate in {
        "all pixels": truth,
        **repairs(sample, floor, CONFIG["rank"]),
    }.items():
        w = np.linalg.solve(estimate, d.faint)
        centre = mean if name == "all pixels" else sample.mean(0)
        maps[name] = ((view - centre) @ w / (w @ d.faint)).tolist()
        says[name] = judge(estimate)

    # a filter for each column of the detector, against one filter with an average for
    # each column. Both learn from half of the rows and are judged on the other half
    own, shared = [], []
    w = np.linalg.solve(truth, d.faint)
    for column in range(0, d.light.shape[1]):
        rows = np.flatnonzero(d.clean[:, column])
        blocks = (rows // CONFIG["block"]) % 2
        for part in (0, 1):
            here, there = (
                np.log(d.light[rows[blocks == p], column]) for p in (part, 1 - part)
            )
            c = matrix(
                estimate_cov_lowrank(
                    here[None], here.mean(0), rank=CONFIG["rank"], tikhonov=floor
                )
            )
            v = np.linalg.solve(c, d.faint)
            own.append((there - here.mean(0)) @ v / (v @ d.faint))
            shared.append((there - here.mean(0)) @ w / (w @ d.faint))

    pooled = lambda parts: float(np.sqrt(np.mean(np.concatenate(parts) ** 2)))

    # the average of each column taken away first, and the covariance learned after that
    even = np.log(d.light)
    even = even - np.nanmean(np.where(d.clean[..., None], even, np.nan), axis=0)
    _, smooth = learn(even[d.clean])
    w = np.linalg.solve(matrix(smooth), d.faint) / (
        d.faint @ np.linalg.solve(matrix(smooth), d.faint)
    )
    # the patterns beyond those that are kept, over the noise of the instrument
    rest = lambda c: float(np.linalg.eigvalsh(c)[: -CONFIG["rank"]].mean() / floor)

    values = np.linalg.eigvalsh(truth)[::-1]
    save(
        "covariance",
        dict(
            nm=d.nm.tolist(),
            bands=bands,
            clean=len(ground),
            best=judge.best,
            floor=floor,
            level=float(np.trace(truth) / bands),  # the mean variance of a channel
            values=values.tolist(),
            vectors=np.linalg.eigh(truth)[1][:, ::-1][:, :4].T.tolist(),
            speaks=(  # the share of the filter's hearing that each pattern brings
                (np.linalg.eigh(truth)[1][:, ::-1].T @ d.faint) ** 2
                / values
                * judge.best**2
            ).tolist(),
            pixels=CONFIG["pixels"],
            few=few,
            theory=theory,
            pulls=pulls.tolist(),
            sweep=sweep,
            picked=picked,
            ranks=ranks,
            maps=maps,
            says=says,
            column=dict(own=pooled(own), shared=pooled(shared)),
            rest=rest(truth),
            even=dict(
                noise=float(score_std(smooth, jnp.asarray(d.faint))),
                instrument=float(np.sqrt(np.sum((w * relative) ** 2))),
                rest=rest(matrix(smooth)),
            ),
        ),
    )
