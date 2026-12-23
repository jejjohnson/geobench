"""Maps with a front whose place and sharpness are known: a step in temperature across
a line that meanders, on a background of eddies, and answers wrong in a known way."""

from __future__ import annotations

import dataclasses

import numpy as np
from jaxtyping import Float
from scipy import ndimage

from geobench.worlds.referees.random_field import matern32_covariance


Maps = Float[np.ndarray, "time y x"]


def _root(points: Float[np.ndarray, "point coord"], length: float) -> np.ndarray:
    # L with L Lᵀ = K, for draws of unit variance; the jitter keeps K positive definite
    covariance = matern32_covariance(points, points, length_scale=length, variance=1.0)
    return np.linalg.cholesky(covariance + 1e-8 * np.eye(len(points)))


@dataclasses.dataclass(frozen=True)
class FrontWorld:
    """Fronts on a square box, drawn with rows to spare so that they can be moved.

    T(y, x) = −(ΔT / 2) tanh((y − c(x)) / w) + e(y, x), with a meander c and eddies e
    drawn from Matérn-3/2 fields; row 0 is the southernmost, and warm.

    Args:
        cells: N, the side of the box   [cells].
        spare: The rows to spare in the south, the furthest a front can be moved.
        step: ΔT   [°C].
        front_width: w   [cells].
        meander: The standard deviation of c   [cells].
        meander_length: Its length scale   [cells].
        eddies: The standard deviation of e   [°C].
        eddy_length: Its length scale, and that of the noise of an answer   [cells].
    """

    cells: int
    spare: int
    step: float
    front_width: float
    meander: float
    meander_length: float
    eddies: float
    eddy_length: float
    _line_root: np.ndarray = dataclasses.field(init=False, repr=False)
    _map_root: np.ndarray = dataclasses.field(init=False, repr=False)

    def __post_init__(self) -> None:
        columns = np.arange(self.cells, dtype=float)
        rows = np.arange(self.cells + self.spare, dtype=float)
        line = np.column_stack([columns, np.zeros_like(columns)])
        grid = np.stack(np.meshgrid(rows, columns, indexing="ij"), axis=-1)
        object.__setattr__(self, "_line_root", _root(line, self.meander_length))
        plane = _root(grid.reshape(-1, 2), self.eddy_length)
        object.__setattr__(self, "_map_root", plane)

    def _smooth_noise(self, count: int, rng: np.random.Generator) -> Maps:
        white = rng.standard_normal((count, len(self._map_root)))
        return (white @ self._map_root.T).reshape(count, -1, self.cells)

    def draw(self, count: int, rng: np.random.Generator) -> Maps:
        """Maps with their rows to spare, (count, cells + spare, cells)   [°C]."""
        white = rng.standard_normal((count, self.cells))
        # c(x), about the middle of the box
        middle = self.spare + (self.cells - 1) / 2.0
        line = middle + self.meander * (white @ self._line_root.T)
        rows = np.arange(self.cells + self.spare)[None, :, None]
        distance = (rows - line[:, None, :]) / self.front_width
        front = -0.5 * self.step * np.tanh(distance)
        return front + self.eddies * self._smooth_noise(count, rng)

    def seen(self, maps: Maps, move: int = 0) -> Maps:
        """The box itself, or with everything in it moved north by whole cells."""
        first = self.spare - move
        return maps[:, first : first + self.cells]

    def answer(
        self,
        maps: Maps,
        noise: Float[np.ndarray, " time"],
        rng: np.random.Generator,
        move: int = 0,
        smooth: float = 0.0,
        other_front: bool = False,
    ) -> Maps:
        """The truth made wrong in a known way, plus smooth noise   [°C].

        Args:
            maps: The truth, as ``draw`` gives it.
            noise: The standard deviation of the noise of each map   [°C].
            rng: The generator of the noise.
            move: How far everything is moved north   [cells].
            smooth: The width of a Gaussian the map is smoothed with   [cells].
            other_front: Whether to start from fronts drawn on their own.
        """
        source = self.draw(len(maps), rng) if other_front else maps
        if smooth:
            source = ndimage.gaussian_filter(
                source, (0.0, smooth, smooth), mode="nearest"
            )
        noises = self.seen(self._smooth_noise(len(maps), rng))
        return self.seen(source, move) + noise[:, None, None] * noises
