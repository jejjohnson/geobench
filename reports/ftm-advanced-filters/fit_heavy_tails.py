"""Tutorial 13.6: a city whose pixels don't follow the bell curve, and three detectors that
know it."""

import numpy as np
from grounds import Grounds
from hunt import RATES, Judge, Scene, even, on_light, save, weigh
from scipy.stats import chi2
from scipy.stats import f as fisher

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def apart(x, covariance):
    """A pixel's squared distance from the mean, in the ground's own noise."""
    return np.einsum("...i,ij,...j->...", x, np.linalg.inv(covariance), x)


def tails(distance, weight, bands):
    """How often a t law with this weight lets a pixel be further away: the squared
    distance over `bands` follows Fisher's law, once the covariance is the t's own."""
    return fisher.sf(distance / bands * weight / (weight - 2), bands, weight)


def weight_of(distance, bands):
    """The degrees of freedom of the t law that fits best: the most likely ones."""
    tries = np.geomspace(*CONFIG["fitted"])
    lengths = distance[:, None] / bands * tries / (tries - 2)
    found = fisher.logpdf(lengths, bands, tries) + np.log(tries / (tries - 2))
    return float(tries[found.mean(0).argmax()])


if __name__ == "__main__":
    s = Scene("city")
    flat = even(s.ln, s.clean)

    def parts(x):
        """The filter's score in noises, and the distance, of every pixel."""
        pixels = x[s.clean]
        covariance = np.cov(pixels.T)
        weights, noise = weigh(covariance, s.faint)
        left = x - pixels.mean(0)
        return left @ weights / noise, apart(left, covariance)

    def fat(weight):
        """Theiler's matched filter for a t law: a far pixel counts less."""

        def run(ln):
            score, distance = parts(even(ln, s.clean))
            return score * np.sqrt((weight - 1) / (weight - 2 + distance))

        return run

    def angle(ln):
        """ACE with its sign: the cosine between the pixel and the fingerprint. Times
        the square root of the channels, clean pixels have a spread of one."""
        score, distance = parts(even(ln, s.clean))
        return score / np.sqrt(distance / s.bands)

    def plain(ln):
        return parts(even(ln, s.clean))[0]

    def light(ln):
        x, mean, weights, noise = on_light(ln, s)
        return (x - mean) @ weights / noise

    grounds = Grounds(s, flat, CONFIG["clusters"], CONFIG["start"])

    def clusters(ln):
        readings, noise, _ = grounds.read(even(ln, s.clean))
        return readings / noise

    ways = {
        "the light": light,
        "its logarithm": plain,
        "the angle": angle,
        **{f"t {w:g}": fat(w) for w in CONFIG["weights"]},
        "two clusters": clusters,
    }
    judge = Judge(s)
    chance = {name: judge(way, CONFIG["falses"]) for name, way in ways.items()}

    score, distance = parts(flat)
    far = distance[s.clean]
    weight = weight_of(far, s.bands)
    lines = np.geomspace(0.1, 100, 61)
    rng = np.random.default_rng(CONFIG["seed"])
    some = np.argwhere(s.clean)[rng.choice(int(s.clean.sum()), CONFIG["dots"], False)]
    here = tuple(some.T)
    dark = s.darker(np.array([CONFIG["amount"]]))[0]
    pixels = flat[s.clean]
    covariance = np.cov(pixels.T)
    weights, noise = weigh(covariance, s.faint)
    moved = flat[here] + dark - pixels.mean(0)
    wide = {name: float(way(s.ln)[s.clean].std()) for name, way in ways.items()}
    bright = np.exp(flat[s.clean]).mean(-1)
    order = np.array_split(np.argsort(bright), 10)
    save(
        "heavy_tails",
        dict(
            clean=int(s.clean.sum()),
            square=s.square,
            bands=s.bands,
            noise=noise,
            rates=RATES.tolist(),
            falses=CONFIG["falses"],
            chance=chance,
            wide=wide,
            weight=weight,
            amount=CONFIG["amount"],
            distance=dict(
                lines=lines.tolist(),
                seen=[float((far / s.bands > v).mean()) for v in lines],
                bell=[float(chi2.sf(v * s.bands, s.bands)) for v in lines],
                t=[float(v) for v in tails(lines * s.bands, weight, s.bands)],
                middle=float(np.median(far) / s.bands),
            ),
            by_light=[
                dict(
                    light=float(bright[i].mean()),
                    far=float(np.median(far[i]) / s.bands),
                )
                for i in order
            ],
            dots=dict(
                clean=[
                    score[here].tolist(),
                    np.sqrt(distance[here] / s.bands).tolist(),
                ],
                gas=[
                    (moved @ weights / noise).tolist(),
                    np.sqrt(apart(moved, covariance) / s.bands).tolist(),
                ],
            ),
        ),
    )
