"""Kernels and regression with them, as the tutorials write them: small, dense, and in
NumPy, so that a reader can follow every step."""

from __future__ import annotations

from collections.abc import Callable
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import cho_factor, cho_solve


if TYPE_CHECKING:
    from jaxtyping import Float

    Rows = Float[np.ndarray, "row feature"]
    Kernel = Callable[[np.ndarray, np.ndarray], np.ndarray]


def squared_distances(first: Rows, second: Rows) -> Float[np.ndarray, "row col"]:
    """‖aᵢ − bⱼ‖² = ‖aᵢ‖² + ‖bⱼ‖² − 2 aᵢ·bⱼ, between two sets of rows.

    Examples:
        >>> squared_distances(np.zeros((1, 2)), np.array([[3.0, 4.0]])).tolist()
        [[25.0]]
    """
    lengths = (first**2).sum(1)[:, None] + (second**2).sum(1)
    return np.maximum(lengths - 2 * first @ second.T, 0)


def rbf(first: Rows, second: Rows, length: float) -> Float[np.ndarray, "row col"]:
    """k(a, b) = exp(−‖a − b‖² / (2ℓ²)), of size one.

    Examples:
        >>> rbf(np.zeros((1, 1)), np.array([[2.0]]), 1.0).round(4).tolist()
        [[0.1353]]
    """
    return np.exp(-squared_distances(first, second) / (2 * length**2))


def matern(
    distance: Float[np.ndarray, ...], length: float, nu: float = 1.5
) -> Float[np.ndarray, ...]:
    """The Matérn kernel of size one, from distances.

    With u = √(2ν) d / ℓ it is e⁻ᵘ for ν = ½, (1 + u) e⁻ᵘ for ν = 3⁄2 and
    (1 + u + u²⁄3) e⁻ᵘ for ν = 5⁄2.

    Args:
        distance: d ≥ 0, in the units of ``length``.
        length: ℓ.
        nu: ν, how smooth the functions are: ½, 3⁄2 or 5⁄2.

    Raises:
        KeyError: If there is no short form for ``nu``.

    Examples:
        >>> matern(np.array([0.0, 1.0]), 1.0, nu=0.5).round(4).tolist()
        [1.0, 0.3679]
    """
    scaled = np.sqrt(2 * nu) * distance / length
    polynomial = {0.5: 1.0, 1.5: 1 + scaled, 2.5: 1 + scaled + scaled**2 / 3}
    return polynomial[nu] * np.exp(-scaled)


def _matern_on_line(nu: float) -> Callable[..., np.ndarray]:
    return lambda a, b, ell: matern(abs(a[:, None] - b), ell, nu)


# k(a, b, ℓ) between two sets of numbers, each of size one and with one length
# (the rational quadratic also has its mixture α)
KERNELS = MappingProxyType(
    {
        "rbf": lambda a, b, ell: np.exp(-0.5 * ((a[:, None] - b) / ell) ** 2),
        "matern52": _matern_on_line(2.5),
        "matern32": _matern_on_line(1.5),
        "matern12": _matern_on_line(0.5),
        "rq": lambda a, b, ell, alpha: (
            (1 + ((a[:, None] - b) / ell) ** 2 / (2 * alpha)) ** -alpha
        ),
        "periodic": lambda a, b, ell: np.exp(
            -2 * (np.sin(np.pi * (a[:, None] - b)) / ell) ** 2
        ),
        "linear": lambda a, b, ell: 1 + a[:, None] * b / ell**2,
        "cubic": lambda a, b, ell: (1 + a[:, None] * b / ell**2) ** 3,
    }
)


def solve_ridge(
    matrix: Float[np.ndarray, "n n"], targets: Float[np.ndarray, "n ..."], ridge: float
) -> Float[np.ndarray, "n ..."]:
    """α = (S + c I)⁻¹ b, by Cholesky.

    Examples:
        >>> solve_ridge(np.eye(2), np.array([2.0, 4.0]), 1.0).tolist()
        [1.0, 2.0]
    """
    return cho_solve(cho_factor(matrix + ridge * np.eye(len(matrix))), targets)


def standardise(old: Rows, new: Rows) -> tuple[Rows, Rows]:
    """Both sets of rows, with the mean and the spread of each column of ``old``.

    Examples:
        >>> standardise(np.array([[1.0], [3.0]]), np.array([[4.0]]))[1].tolist()
        [[2.0]]
    """
    mean, spread = old.mean(0), old.std(0)
    return (old - mean) / spread, (new - mean) / spread


def kernel_ridge(
    features: Rows,
    targets: Float[np.ndarray, " row"],
    new: Rows,
    kernel: Kernel,
    ridge: float,
) -> Float[np.ndarray, " new"]:
    """ŷ = ȳ + k(z, Z) (k(Z, Z) + c I)⁻¹ (y − ȳ), with standardised columns z.

    Args:
        features: What we learn from, a row for each reading.
        targets: y.
        new: The rows to guess.
        kernel: k, between two sets of rows.
        ridge: c.
    """
    seen, asked = standardise(features, new)
    mean = targets.mean()
    weights = solve_ridge(kernel(seen, seen), targets - mean, ridge)
    return mean + kernel(asked, seen) @ weights


class KernelRidge:
    """Kernel ridge regression around the mean of the readings.

    Args:
        kernel: k, of size one.
        x: Where the readings are.
        y: The readings.
        ratio: c = (noise / size)², which is λN.

    Attributes:
        mean: ȳ.
        alpha: α = (K + c I)⁻¹ (y − ȳ).
        size: The size of the kernel for which such readings are most likely.
        noise: The noise that goes with it.
        left_out: The error at each reading, without it and with the mean of the others.
    """

    def __init__(
        self, kernel: Kernel, x: np.ndarray, y: np.ndarray, ratio: float
    ) -> None:
        self.kernel, self.x, self.mean = kernel, x, y.mean()
        inverse = np.linalg.inv(kernel(x, x) + ratio * np.eye(len(x)))
        self.alpha = inverse @ (y - self.mean)
        self.size = np.sqrt((y - self.mean) @ self.alpha / len(x))
        self.noise = self.size * np.sqrt(ratio)
        self.left_out = _left_out(inverse, y)

    def __call__(self, new: np.ndarray) -> np.ndarray:
        """The guess at new places."""
        return self.mean + self.kernel(new, self.x) @ self.alpha


class GaussianProcess:
    """A Gaussian process around the mean of its readings.

    Args:
        kernel: k, with its size.
        x: Where the readings are, as ``kernel`` takes them.
        y: The readings.
        noise: The noise of a reading.

    Attributes:
        evidence: log p(y), at the mean of the readings.
        left_out: For each reading without itself, the error and its expected size.
    """

    def __init__(
        self, kernel: Kernel, x: np.ndarray, y: np.ndarray, noise: float
    ) -> None:
        self.kernel, self.x, self.noise = kernel, x, noise
        covariance = kernel(x, x) + noise**2 * np.eye(len(x))
        self.inverse = np.linalg.inv(covariance)
        self.mean = y.mean()
        self.alpha = self.inverse @ (y - self.mean)
        # log p(y) = −½ (y − ȳ)ᵀ α − ½ log|K| − ½ n log 2π
        self.evidence = float(
            -0.5 * (y - self.mean) @ self.alpha
            - 0.5 * np.linalg.slogdet(covariance)[1]
            - 0.5 * len(x) * np.log(2 * np.pi)
        )
        spread = 1 / np.sqrt(np.diag(self.inverse))
        self.left_out = _left_out(self.inverse, y), spread

    def __call__(self, new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and spread of a new reading, its noise included."""
        across = self.kernel(new, self.x)
        own = np.array([self.kernel(one[None], one[None])[0, 0] for one in new])
        known = np.einsum("ij,jk,ik->i", across, self.inverse, across)
        return self.mean + across @ self.alpha, np.sqrt(own + self.noise**2 - known)


def _left_out(inverse: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The error at each reading when it is left out, and the mean is the others'."""
    others = (y.sum() - y) / (len(y) - 1)
    return (inverse @ y - others * inverse.sum(1)) / np.diag(inverse)


def typical_distance(rows: Rows) -> float:
    """The median distance between two different rows.

    Examples:
        >>> float(typical_distance(np.array([[0.0], [1.0], [3.0]])))
        2.0
    """
    apart = np.sqrt(squared_distances(rows, rows))
    return np.median(apart[np.triu_indices(len(rows), 1)])


class KernelComponents:
    """The leading components of a kernel (kernel PCA), and where new rows are on them.

    The eigenvectors of the centred matrix H K H, with H = I − 1 1ᵀ⁄n.

    Args:
        rows: What the components are learned from.
        many: How many of them.
        length: ℓ of the RBF. With None the kernel is the dot product, and this is
            PCA.

    Attributes:
        values: The eigenvalues, largest first.
        vectors: The eigenvectors, one a column.
        scores: Where the rows are: the eigenvectors times the roots of the eigenvalues.
        share: The share of the variance in each component.
    """

    def __init__(self, rows: Rows, many: int, length: float | None = None) -> None:
        self.rows, self.length = rows, length
        gram = self._kernel(rows)
        self._column, self._all = gram.mean(0), gram.mean()
        centred = gram - self._column - self._column[:, None] + self._all
        values, vectors = np.linalg.eigh(centred)
        self.values = values[::-1][:many]
        self.vectors = vectors[:, ::-1][:, :many]
        self.share = self.values / (np.trace(gram) - len(gram) * self._all)
        self.scores = self.vectors * np.sqrt(self.values)

    def __call__(self, new: Rows) -> Float[np.ndarray, "new component"]:
        """Where new rows are on the components."""
        across = self._kernel(new)
        centred = across - across.mean(1, keepdims=True) - self._column + self._all
        return centred @ (self.vectors / np.sqrt(self.values))

    def _kernel(self, new: Rows) -> np.ndarray:
        if self.length is None:
            return new @ self.rows.T
        return rbf(new, self.rows, self.length)


def yearly_waves(year: np.ndarray, pairs: int = 2) -> Float[np.ndarray, "time column"]:
    """A constant and the waves of one year, half a year and so on, as columns.

    Args:
        year: The time   [year].
        pairs: How many waves, a cosine and a sine each.

    Examples:
        >>> yearly_waves(np.array([0.0]), pairs=1).tolist()
        [[1.0, 1.0, 0.0]]
    """
    waves = [
        wave(2 * np.pi * number * year)
        for number in range(1, pairs + 1)
        for wave in (np.cos, np.sin)
    ]
    return np.column_stack([np.ones(len(year)), *waves])
