"""How well a leak at every place of the square would explain a picture.

For a leak at s, a wind u and a strength m = Q / U the picture should be m U h_u(r − s),
with h the footprint of the pixel at r. A cell may be off by the noise and by a share of
its own gas, since the real plume is torn:

    ln p(y | s, u, m) = −½ Σ_r [(y_r − g_r)² / v_r + ln v_r],   v = σ² + (τ g)²

The same plume, slid around, serves all places, so the sum over r is a correlation and
the fast Fourier transform does all places at once.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from air import HERE, HOUR, Footprints
from field import CELL, CELLS, NOISE, points, wind_prior
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import logsumexp

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LEARNED = HERE / "fits/trust.json"
TURNS = np.arange(CONFIG["turns"]) * 2 * np.pi / CONFIG["turns"]
SPEEDS = np.array(CONFIG["speeds"])
LINES = np.geomspace(*CONFIG["lines"])  # kg/h for each m/s
SIZE = 2 * CELLS
# places twice as fine as the cells: (0, 0), (0, 1), (1, 0), (1, 1) halves
HALVES = [(a, b) for a in points(CELL, 2) for b in points(CELL, 2)]
PLACES = (np.arange(2 * CELLS) + 0.5) * CELL / 2


def shapes(turn, speed, footprints):
    """What 1 kg/s puts into the cells around a leak (half, north, east), where the leak
    lies in the cell 0 and cells to the west and south come last, as a transform has
    it."""
    steps = np.fft.fftfreq(SIZE, 1 / SIZE) * CELL
    fine = points(CELL, CONFIG["points"])
    at = (steps[:, None] + fine).ravel()
    made = []
    for north, east in HALVES:
        e, n = np.meshgrid(at - east, at - north)
        gas = footprints(
            e * np.cos(turn) + n * np.sin(turn),
            -e * np.sin(turn) + n * np.cos(turn),
            speed,
        )
        k = CONFIG["points"]
        made.append(gas.reshape(SIZE, k, SIZE, k).mean((1, 3)))
    return np.stack(made)


class Who:
    """The sums for all winds and strengths, ready for any picture."""

    def __init__(self, torn=None, trust=None, footprints=None):
        footprints = footprints or Footprints()
        if torn is None:
            learned = json.loads(LEARNED.read_text())
            torn, trust = learned["torn"], learned["trust"]
        self.trust = trust
        rate = LINES[None, :] * SPEEDS[:, None] / HOUR  # (speed, line), kg/s
        one = np.zeros((SIZE, SIZE), "float32")
        one[:CELLS, :CELLS] = 1
        turned = lambda x: np.conj(np.fft.rfft2(x).astype("complex64"))

        def sums(turn):
            h = np.stack([shapes(turn, u, footprints) for u in SPEEDS])
            # what the cells should hold, in noises (speed, line, half, north, east)
            g = np.einsum("sl,shij->slhij", rate / NOISE, h).astype("float32")
            v = 1 + (torn * g) ** 2
            size = np.fft.rfft2(one) * turned(g**2 / v + np.log(v))
            size = np.fft.irfft2(size, (SIZE, SIZE))[..., :CELLS, :CELLS]
            return turned(1 / v - 1), turned(g / v), size.astype("float32")

        # (turn, speed, line, half, ...)
        made = zip(*map(sums, TURNS), strict=True)
        self.squares, self.products, self.size = map(np.stack, made)
        self.rates = rate * HOUR

        @jax.jit
        def fit(squares, products, size, y):
            pad = jnp.zeros((SIZE, SIZE), "float32").at[:CELLS, :CELLS]
            a, b = jnp.fft.rfft2(pad.set(y**2)), jnp.fft.rfft2(pad.set(y))
            back = jnp.fft.irfft2(a * squares - 2 * b * products, (SIZE,) * 2)
            return -0.5 * (back[..., :CELLS, :CELLS] + size)

        self.fit = fit

    def __call__(self, seen, told_turn, told_wind, wrong=None):
        """The sum of the two `parts`, the first times the trust (wind, line, half,
        north, east), with the numbers of the winds."""
        keep, fits, prior = self.parts(seen, told_turn, told_wind, wrong)
        return keep, self.trust * fits + prior

    def parts(self, seen, told_turn, told_wind, wrong=None):
        """The pieces of ln p(y, turn, speed, line | place), for the winds that the
        prior allows.

        Returns:
            the numbers of those winds (wind, 2), ln p(y | place, turn, speed, line)
            less that of an empty picture (wind, line, half, north, east), and the
            logarithm of the prior of all but the place.
        """
        weight = wind_prior(TURNS, SPEEDS, told_turn, told_wind, wrong)
        keep = np.argwhere(weight > 1e-4 * weight.max())
        y = jnp.asarray(seen / NOISE, "float32")
        a, s = keep.T
        fits = np.concatenate(
            [
                np.asarray(
                    self.fit(
                        self.squares[a[i : i + 8], s[i : i + 8]],
                        self.products[a[i : i + 8], s[i : i + 8]],
                        self.size[a[i : i + 8], s[i : i + 8]],
                        y,
                    )
                )
                for i in range(0, len(keep), 8)
            ]
        )
        leak = CONFIG["leak"]
        off = np.log(self.rates[s] / leak["middle"]) / leak["spread"]
        strength = -0.5 * off**2
        strength -= logsumexp(strength, axis=1, keepdims=True)
        prior = np.log(weight[a, s])[:, None] + strength
        return keep, fits, prior[..., None, None, None]


def places(values):
    """ln p(y | place) over the places 100 m apart (north, east)."""
    by_half = logsumexp(values, axis=(0, 1))
    out = np.empty((2 * CELLS, 2 * CELLS))
    for k, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        out[a::2, b::2] = by_half[k]
    return out


def read_at(places_map, sites):
    """The map at the sites, between its places."""
    at = np.asarray(sites)[:, ::-1].T / (CELL / 2) - 0.5
    return map_coordinates(places_map, at, order=1, mode="nearest")


def near_by(places_map, slack):
    """The map, averaged over the places around each: ln of a mean with the weights of a
    bell of width `slack` [m]. A torn plume seems to come from a little beside its
    leak."""
    if not slack:
        return places_map
    top = places_map.max()
    soft = gaussian_filter(np.exp(places_map - top), slack / (CELL / 2), mode="nearest")
    return np.log(soft + 1e-300) + top


def chances(places_map, sites, weight, nobody, slack):
    """P(site j | y) for every site and, first, for nobody on the map.

    Args:
        places_map: ln p(y | place).
        sites: east and north   [m].
        weight: how likely each site was before, up to a factor.
        nobody: how likely it was before that the leak is at none of the sites.
        slack: see `near_by`.
    """
    weight = np.asarray(weight) / np.sum(weight)
    near = read_at(near_by(places_map, slack), sites)
    with np.errstate(divide="ignore"):  # a chance of zero stays zero
        score = np.append(
            np.log(nobody) + logsumexp(places_map) - np.log(places_map.size),
            np.log((1 - nobody) * weight) + near,
        )
    return np.exp(score - logsumexp(score))
