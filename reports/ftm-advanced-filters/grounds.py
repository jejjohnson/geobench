"""Kinds of ground: a Gaussian mixture of a scene's pixels, and a filter for each part."""

import numpy as np
from hunt import HERE, Judge, Scene, even, robust, weigh
from sklearn.mixture import GaussianMixture

from geobench.tutorials.settings import read_settings


MIXTURE = read_settings(HERE / "fit_clusters.py")
SORTING = read_settings(HERE / "fit_how_many_clusters.py")


def mixture(values, clean, clusters, seed=MIXTURE["seed"]):
    """A Gaussian mixture of the clean pixels, its clusters from bright to dark."""
    some = values[clean][:: MIXTURE["every"]]
    fit = GaussianMixture(clusters, random_state=seed, max_iter=MIXTURE["rounds"]).fit(
        some
    )
    order = np.argsort(-fit.means_.mean(1))
    for name in ("weights_", "means_", "covariances_", "precisions_cholesky_"):
        setattr(fit, name, getattr(fit, name)[order])
    return fit


def kinds_of(fit, values):
    return fit.predict(values.reshape(-1, values.shape[-1])).reshape(values.shape[:2])


class Grounds:
    """A mixture of so many grounds. It sorts the pixels by their strongest patterns,
    each brought to the same spread, and learns a filter in all channels for each."""

    def __init__(self, scene, flat, clusters, start):
        self.scene, self.clusters = scene, clusters
        pixels = flat[scene.clean]
        self.middle = pixels.mean(0)
        values, vectors = np.linalg.eigh(np.cov(pixels.T))
        strong = slice(-SORTING["patterns"], None)
        self.turn = vectors[:, strong] / np.sqrt(values[strong])
        self.fit = mixture(
            self.patterns(flat),
            scene.clean,
            clusters,
            start,
        )
        left = self.patterns(flat)[scene.clean][1 :: MIXTURE["every"]]
        self.bic = float(self.fit.bic(left))  # of pixels that it wasn't fitted to

    def patterns(self, values):
        return (values - self.middle) @ self.turn

    def read(self, values, learn=None, way="hard"):
        """Readings, the noise expected of each, and the pixels behind each filter.

        `way` is `hard`, `shared` (the clusters borrow from what they have in common)
        or `soft` (a pixel is read by every filter, weighed with its chances).
        """
        s, learn = self.scene, self.scene.clean if learn is None else learn
        flat = self.patterns(values).reshape(-1, self.turn.shape[1])
        chances = self.fit.predict_proba(flat).reshape(*s.shape, -1)
        kinds = chances.argmax(-1)
        mine = [values[learn & (kinds == k)] for k in range(self.clusters)]
        counts = np.array([len(v) for v in mine])
        own = [
            np.cov(v.T) if len(v) > 1 else np.zeros((s.bands, s.bands)) for v in mine
        ]
        common = np.einsum("k,kij->ij", counts / counts.sum(), np.array(own))
        readings = np.zeros((*s.shape, self.clusters))
        noise = np.zeros(self.clusters)
        for k in range(self.clusters):
            n, c = counts[k], own[k]
            if way == "shared" or n <= s.bands + 2:  # too few for a filter of its own
                pool = SORTING["pool"]
                c = (n * c + pool * common) / (n + pool)
            weights, noise[k] = weigh(c, s.faint)
            middle = mine[k].mean(0) if n else values[learn].mean(0)
            readings[..., k] = (values - middle) @ weights
        if way == "soft":
            trust = chances / noise**2
            total = trust.sum(-1)
            return (trust * readings).sum(-1) / total, total**-0.5, counts
        best = np.take_along_axis(readings, kinds[..., None], -1)[..., 0]
        return best, noise[kinds], counts


def with_clusters(count):
    """Everything that tutorial 13.2 measures for so many clusters in the city."""
    s = Scene("city")
    flat = even(s.ln, s.clean)
    block = (np.arange(s.shape[0]) // MIXTURE["block"]) % 2 == 0
    learn, there = s.clean & block[:, None], s.clean & ~block[:, None]
    starts = SORTING["starts"] if count > 1 else SORTING["starts"][:1]
    runs = [Grounds(s, flat, count, start) for start in starts]
    row = dict(clusters=count, bic=float(np.median([g.bic for g in runs])))
    judge = Judge(s)
    for way in ("hard", "shared", "soft") if count > 1 else ("hard",):
        tries = []
        for g in runs:
            readings, noise, counts = g.read(flat, learn, way)
            score = (readings / noise)[there]
            read = readings[there]
            tries.append([robust(read), read.std(), score.std(), counts.min()])
        names = ("middle", "spread", "honest", "smallest")
        row[way] = dict(zip(names, np.median(tries, 0).tolist(), strict=True))
        if count in SORTING["judged"]:

            def method(ln, way=way):
                readings, noise, _ = runs[0].read(even(ln, s.clean), way=way)
                return readings / noise

            row[way]["chance"] = judge(method)
    return row
