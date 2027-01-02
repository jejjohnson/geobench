"""The chain that 35.1 and 35.5 share: a scene's light becomes a map of gas, the map
becomes finds, a find becomes a mass and a length, and plumes of known leaks go through
the same steps to say how wrong each of them is."""

from functools import partial

import numpy as np
from opened import Opened
from scipy.ndimage import (
    binary_dilation,
    gaussian_filter,
    map_coordinates,
    median_filter,
)
from scipy.stats import rice
from shelf import REPORTS

from geobench.tutorials.groups import touching_groups
from geobench.tutorials.settings import read_settings


from balance import MADE, draw_mask, mass_and_length  # isort: skip
from hunt import even, robust, weigh  # isort: skip


CONFIG = read_settings(__file__)
PLUME_SIZE, SOURCE = MADE["size"], MADE["source"]


def around(values, step, side):
    """The running middle of a map, over `side` blocks of `step` pixels."""
    middle = median_filter(values[::step, ::step], side)
    full = np.kron(middle, np.ones((step, step)))
    return full[: values.shape[0], : values.shape[1]]


smooth_ground = partial(around, **CONFIG["around"])


class Picture(Opened):
    """A scene read twice: what the first reading finds doesn't teach the second."""

    def __init__(self, name):
        super().__init__(name)
        self.read_light()
        names, _ = touching_groups(np.abs(self.score) > CONFIG["line"], CONFIG["least"])
        grown = binary_dilation(names > 0, iterations=CONFIG["grow"])
        self.clean = self.sees & ~grown
        self.read_light()

    def read_light(self):
        """The map of gas, ppm m, and how many noises its blurred version holds."""
        flat = even(self.ln, self.clean)
        pixels = flat[self.clean]
        self.cov = np.cov(pixels.T)
        self.weights, self.expected = weigh(self.cov, self.faint)
        self.toward = np.linalg.solve(self.cov, self.faint)
        self.flat = (flat - pixels.mean(0)).astype("float32")
        raw = self.flat @ self.weights
        self.gas_map = np.where(self.sees, raw - smooth_ground(raw), 0)
        self.noise = robust(self.gas_map[self.clean])
        blurred = gaussian_filter(self.gas_map, CONFIG["blur"])
        self.soft = {CONFIG["blur"]: robust(blurred[self.clean])}
        self.score = blurred / self.soft[CONFIG["blur"]]

    def reads(self, gas):
        """What the filter reads of some gas, ppm m. Much gas darkens less per ppm m."""
        return np.interp(gas, np.r_[0, self.gas], np.r_[0, self.kept @ self.weights])

    def methane_share(self, mask, light=None):
        """How much of what is odd about some pixels methane explains, 0 to 1: their
        mean light against that of a ring around them, in the ground's own units."""
        light = self.flat if light is None else light
        inner, outer = CONFIG["ring"]
        ring = binary_dilation(mask, iterations=outer) & ~binary_dilation(
            mask, iterations=inner
        )
        odd = light[mask].mean(0) - light[ring].mean(0)
        along = (odd @ self.toward) ** 2 / (self.faint @ self.toward)
        return float(along / (odd @ np.linalg.solve(self.cov, odd)))

    def finds(self, sign=1):
        """Groups of touching pixels above the line, the strongest first."""
        rule, rows = CONFIG, []
        high = (sign * self.score > rule["line"]) & self.sees
        names, _ = touching_groups(high, rule["least"])
        for k in np.unique(names)[1:]:
            mask = names == k
            at = np.unravel_index(
                np.where(mask, sign * self.score, 0).argmax(), mask.shape
            )
            rows.append(
                dict(
                    at=tuple(int(v) for v in at),
                    pixels=int(mask.sum()),
                    score=float(self.score[at]),
                    share=self.methane_share(mask),
                    grey=float(self.grey[mask].mean() / np.median(self.grey)),
                    strange=float(self.strange(mask)),
                )
            )
        return sorted(rows, key=lambda r: -abs(r["score"]))

    def strange(self, mask):
        """How far some pixels lie from the clean ones, 1 for a usual pixel."""
        odd = self.flat[mask]
        return float((odd * np.linalg.solve(self.cov, odd.T).T).sum(1).mean()) / (
            self.bands
        )

    def size_up(self, reading, source, **rule):
        """The mask of a plume, its kg and its length in m, by kind of length."""
        mask = draw_mask(reading, self, near=source, **rule)
        return mask, mass_and_length(reading, mask, self, source)


def torn(name="plumes"):
    """The ragged plumes of chapter 19, kg/m2 of 1 kg/h on their own pixels, and the
    wind at 10 m of each   [m/s]."""
    with np.load(REPORTS / f"ftm-mass-balance/fits/{name}.npz") as f:
        gas, worlds = f["gas"][: MADE["count"]], f["worlds"][: MADE["count"]]
    return gas / 1000, worlds[:, 0]


def laid(gas, turn, shape, source, pixel):
    """A plume turned by an angle, on the pixels of another picture."""
    rows, columns = np.indices(shape, dtype=float)
    down, right = (rows - source[0]) * pixel[0], (columns - source[1]) * pixel[1]
    along = right * np.cos(turn) + down * np.sin(turn)
    across = down * np.cos(turn) - right * np.sin(turn)
    at = [SOURCE[0] + across / PLUME_SIZE, SOURCE[1] + along / PLUME_SIZE]
    return map_coordinates(gas, at, order=1)


class Winds:
    """The wind that a weather model stands for: chapter 2's rule for HRRR, an arrow
    that is stretched and then blurred."""

    def __init__(self, rule):
        self.stretch, self.still, self.grows = rule

    def blur(self, wind):
        return np.sqrt(self.still**2 + (self.grows * wind) ** 2)

    def chance(self, true, said):
        """The density of the true speed, when the model says `said`."""
        s = self.blur(said)
        return rice.pdf(true / s, self.stretch * said / s) / s

    def draw(self, said, count, rng):
        s = self.blur(said)
        return np.hypot(
            self.stretch * said + s * rng.standard_normal(count),
            s * rng.standard_normal(count),
        )

    def said_for(self, true, rng):
        """What the model could have said when the wind was `true`."""
        said = np.linspace(*CONFIG["said"])
        chance = self.chance(true, said)
        return float(rng.choice(said, p=chance / chance.sum()))
