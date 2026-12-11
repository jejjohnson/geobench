"""The strategies the knowledge base's cost claims are measured on, each as its NumPy
notation states it, with the inputs a size calls for and a check of the output."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import scipy.fft
import scipy.linalg


Inputs = dict[str, Any]


@dataclasses.dataclass(frozen=True)
class CostCase:
    """One strategy to time: its notation, the inputs a size calls for, a check.

    Attributes:
        run: The strategy, as its NumPy notation states it, called with ``inputs``.
        inputs: Makes the inputs at given sizes from a generator.
        check: Whether an output is right for its inputs, against a reference that
            does not use the strategy.
        drop: Inputs the check reads and the strategy does not take.
    """

    run: Callable[..., Any]
    inputs: Callable[[Mapping[str, float], np.random.Generator], Inputs]
    check: Callable[[Inputs, Any], bool]
    drop: tuple[str, ...] = ()

    def arguments(self, inputs: Inputs) -> Inputs:
        """The inputs the strategy takes.

        Examples:
            >>> case = CASES["eigen_decomposition"]
            >>> sorted(case.arguments({"matrix": 1, "right_side": 2}))
            ['matrix']
        """
        return {name: value for name, value in inputs.items() if name not in self.drop}


def _size(sizes: Mapping[str, float], symbol: str) -> int:
    return int(sizes[symbol])


# --- encodings ---


def bit_packed_mask(values: np.ndarray) -> np.ndarray:
    """One bit per cell, eight cells to a byte.

    Examples:
        >>> bit_packed_mask(np.array([1, 0, 0, 0, 0, 0, 0, 1])).tolist()
        [129]
    """
    return np.packbits(values.astype(bool))


def run_length_encoding(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The value and length of each run of equal cells.

    Examples:
        >>> run_values, lengths = run_length_encoding(np.array([0, 0, 1, 1, 1, 0]))
        >>> run_values.tolist(), lengths.tolist()
        ([0, 1, 0], [2, 3, 1])
    """
    changed = values[1:] != values[:-1]
    starts = np.flatnonzero(np.r_[True, changed])
    lengths = np.diff(np.r_[starts, values.size])
    return values[starts], lengths


def _mask(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    # runs of mean length 20, as a mask with a few hundred pieces has
    flips = rng.random(_size(sizes, "n")) < 0.05
    return {"values": (np.cumsum(flips) % 2).astype(np.uint8)}


def _unpacks(inputs: Inputs, packed: np.ndarray) -> bool:
    cells = np.unpackbits(packed)[: inputs["values"].size]
    return bool(np.array_equal(cells, inputs["values"]))


def _repeats(inputs: Inputs, runs: tuple[np.ndarray, np.ndarray]) -> bool:
    run_values, lengths = runs
    return bool(np.array_equal(np.repeat(run_values, lengths), inputs["values"]))


# --- windows ---


def running_window_by_prefix_sums(values: np.ndarray, width: int) -> np.ndarray:
    """The mean of each window of ``width`` values, from one running sum.

    x̄ᵢ = (Sᵢ₊w − Sᵢ) / w, with Sₖ = ∑_{j<k} xⱼ.

    Examples:
        >>> running_window_by_prefix_sums(np.array([1.0, 2.0, 3.0, 4.0]), 2).tolist()
        [1.5, 2.5, 3.5]
    """
    total = np.concatenate([[0.0], np.cumsum(values)])
    return (total[width:] - total[:-width]) / width


def window_aggregate(values: np.ndarray, width: int) -> np.ndarray:
    """The mean of each window of ``width`` values, each window summed afresh.

    Examples:
        >>> window_aggregate(np.array([1.0, 2.0, 3.0, 4.0]), 2).tolist()
        [1.5, 2.5, 3.5]
    """
    windows = np.lib.stride_tricks.sliding_window_view(values, width)
    return windows.mean(axis=-1)


def _series(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    return {"values": rng.random(_size(sizes, "n")), "width": _size(sizes, "w")}


def _window_means(inputs: Inputs, means: np.ndarray) -> bool:
    values, width = inputs["values"], inputs["width"]
    expected = [values[i : i + width].mean() for i in range(values.size - width + 1)]
    return bool(np.allclose(means, expected))


# --- derivatives on a periodic line ---


def finite_difference_derivative(field: np.ndarray, spacing: float) -> np.ndarray:
    """∂f/∂x by second-order centred differences.

    Examples:
        >>> finite_difference_derivative(np.array([0.0, 1.0, 4.0, 9.0]), 1.0).tolist()
        [0.0, 2.0, 4.0, 6.0]
    """
    return np.gradient(field, spacing, edge_order=2)


def spectral_derivative(field: np.ndarray, wavenumber: np.ndarray) -> np.ndarray:
    """∂f/∂x of a periodic field: ∂f/∂x = 𝔉⁻¹[i k 𝔉[f]].

    Examples:
        >>> x = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        >>> k = np.fft.rfftfreq(8, d=x[1]) * 2 * np.pi
        >>> bool(np.allclose(spectral_derivative(np.sin(x), k), np.cos(x)))
        True
    """
    spectrum = np.fft.rfft(field)
    return np.fft.irfft(1j * wavenumber * spectrum, n=field.size)


def _periodic_line(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    cells = _size(sizes, "P")
    x = np.linspace(0.0, 2.0 * np.pi, cells, endpoint=False)
    spacing = x[1] - x[0]
    # a smooth field with a random phase, so the run is not one cached shape
    field = np.sin(3.0 * x + rng.random())
    wavenumber = np.fft.rfftfreq(cells, d=spacing) * 2.0 * np.pi
    return {"field": field, "spacing": spacing, "wavenumber": wavenumber, "x": x}


def _slopes(inputs: Inputs, derivative: np.ndarray) -> bool:
    phase = np.arcsin(inputs["field"][0])
    expected = 3.0 * np.cos(3.0 * inputs["x"] + phase)
    # second order: the error of 3 cos(3x) is at most 3 (3 h)² / 6; twice that bounds it
    tolerance = (3.0 * inputs["spacing"]) ** 2
    return bool(np.allclose(derivative[1:-1], expected[1:-1], atol=tolerance))


# --- convolutions ---


def convolution(field: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """(f ∗ g)ᵢ = ∑ⱼ fᵢ₋ⱼ gⱼ, summed directly, the same length as f.

    Examples:
        >>> convolution(np.array([0.0, 1.0, 0.0]), np.array([1.0, 2.0, 1.0])).tolist()
        [1.0, 2.0, 1.0]
    """
    return np.convolve(field, kernel, mode="same")


def fft_convolution(field: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """f ∗ g = 𝔉⁻¹[𝔉[f] 𝔉[g]], padded so that nothing wraps, the same length as f.

    The padded length is the next one whose prime factors are small, as FFT codes
    choose it: an awkward length can cost several times as much.

    Examples:
        >>> kernel = np.array([1.0, 2.0, 1.0])
        >>> result = fft_convolution(np.array([0.0, 1.0, 0.0]), kernel)
        >>> bool(np.allclose(result, [1.0, 2.0, 1.0]))
        True
    """
    needed = field.size + kernel.size - 1
    length = scipy.fft.next_fast_len(needed, real=True)
    product = np.fft.rfft(field, length) * np.fft.rfft(kernel, length)
    full = np.fft.irfft(product, length)
    start = (kernel.size - 1) // 2
    return full[start : start + field.size]


def _field_and_kernel(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    return {
        "field": rng.random(_size(sizes, "P")),
        "kernel": rng.random(_size(sizes, "w")),
    }


def _convolved(inputs: Inputs, smoothed: np.ndarray) -> bool:
    field, kernel = inputs["field"], inputs["kernel"]
    padded = np.pad(field, kernel.size)
    full = [
        sum(padded[i - j] * kernel[j] for j in range(kernel.size))
        for i in range(kernel.size, kernel.size + field.size + kernel.size - 1)
    ]
    start = (kernel.size - 1) // 2
    return bool(np.allclose(smoothed, full[start : start + field.size]))


# --- searching sorted times ---


def binary_search(sorted_values: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Where each query would go in a sorted array, by halving.

    Examples:
        >>> binary_search(np.array([1.0, 3.0, 5.0]), np.array([0.0, 4.0])).tolist()
        [0, 2]
    """
    return np.searchsorted(sorted_values, queries, side="left")


def as_of_join(left_time: np.ndarray, right_time: np.ndarray) -> np.ndarray:
    """For each left time, the last right time at or before it, by one merge.

    Both arrays are sorted; the merged order puts a right time before an equal
    left time, and a running count of right times is the partner. -1 when none.

    Examples:
        >>> as_of_join(np.array([0.5, 2.0, 9.0]), np.array([1.0, 2.0, 3.0])).tolist()
        [-1, 1, 2]
    """
    times = np.concatenate([right_time, left_time])
    from_left = np.r_[np.zeros(right_time.size, bool), np.ones(left_time.size, bool)]
    order = np.argsort(times, kind="stable")
    rights_so_far = np.cumsum(~from_left[order]) - 1
    lefts = from_left[order]
    partner = np.empty(left_time.size, dtype=np.int64)
    partner[order[lefts] - right_time.size] = rights_so_far[lefts]
    return partner


def _sorted_times(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    return {
        "sorted_values": np.sort(rng.random(_size(sizes, "n"))),
        "queries": rng.random(_size(sizes, "m")),
    }


def _positions(inputs: Inputs, position: np.ndarray) -> bool:
    import bisect

    values = inputs["sorted_values"].tolist()
    expected = [bisect.bisect_left(values, query) for query in inputs["queries"]]
    return bool(np.array_equal(position, expected))


def _two_records(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    return {
        "left_time": np.sort(rng.random(_size(sizes, "nl"))),
        "right_time": np.sort(rng.random(_size(sizes, "nr"))),
    }


def _partners(inputs: Inputs, partner: np.ndarray) -> bool:
    expected = np.searchsorted(inputs["right_time"], inputs["left_time"], "right") - 1
    return bool(np.array_equal(partner, expected))


# --- dense matrices ---


def eigen_decomposition(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A = V Λ Vᵀ for a symmetric A.

    Examples:
        >>> values, _ = eigen_decomposition(np.diag([2.0, 1.0]))
        >>> values.tolist()
        [1.0, 2.0]
    """
    return np.linalg.eigh(matrix)


def singular_value_decomposition(
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A = U S Vᵀ, thin.

    Examples:
        >>> _, singular, _ = singular_value_decomposition(np.diag([3.0, 2.0]))
        >>> singular.tolist()
        [3.0, 2.0]
    """
    return np.linalg.svd(matrix, full_matrices=False)


def cholesky_solve(matrix: np.ndarray, right_side: np.ndarray) -> np.ndarray:
    """x = A⁻¹ b through A = L Lᵀ and two triangular solves.

    Examples:
        >>> solution = cholesky_solve(np.diag([2.0, 4.0]), np.array([2.0, 2.0]))
        >>> bool(np.allclose(solution, [1.0, 0.5]))
        True
    """
    factor = scipy.linalg.cho_factor(matrix)
    return scipy.linalg.cho_solve(factor, right_side)


def _symmetric(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    columns = _size(sizes, "n")
    square = rng.standard_normal((columns, columns))
    # A = B Bᵀ + n I: symmetric and well conditioned
    matrix = square @ square.T + columns * np.eye(columns)
    return {"matrix": matrix, "right_side": rng.standard_normal(columns)}


def _tall(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    shape = (_size(sizes, "m"), _size(sizes, "n"))
    return {"matrix": rng.standard_normal(shape)}


def _eigenpairs(inputs: Inputs, pairs: tuple[np.ndarray, np.ndarray]) -> bool:
    values, vectors = pairs
    return bool(np.allclose(inputs["matrix"] @ vectors, vectors * values))


def _rebuilds(inputs: Inputs, parts: tuple[np.ndarray, ...]) -> bool:
    left, singular, right = parts
    return bool(np.allclose((left * singular) @ right, inputs["matrix"]))


def _solves(inputs: Inputs, solution: np.ndarray) -> bool:
    return bool(np.allclose(inputs["matrix"] @ solution, inputs["right_side"]))


# --- sorting ---


def radix_sort(keys: np.ndarray) -> np.ndarray:
    """The order of 16-bit integer keys, digit by digit.

    Examples:
        >>> radix_sort(np.array([3, 1, 2])).tolist()
        [1, 2, 0]
    """
    return np.argsort(keys.astype(np.uint16), kind="stable")


def sort_by_key(keys: np.ndarray) -> np.ndarray:
    """The order of keys, largest first, equal keys in their first order.

    Examples:
        >>> sort_by_key(np.array([1.0, 3.0, 2.0])).tolist()
        [1, 2, 0]
    """
    return np.argsort(-keys, kind="stable")


def _integer_keys(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    return {"keys": rng.integers(0, 2**16, _size(sizes, "n"))}


def _real_keys(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    return {"keys": rng.random(_size(sizes, "n"))}


def _ascending(inputs: Inputs, order: np.ndarray) -> bool:
    return bool(np.all(np.diff(inputs["keys"][order]) >= 0))


def _descending(inputs: Inputs, order: np.ndarray) -> bool:
    return bool(np.all(np.diff(inputs["keys"][order]) <= 0))


CASES: dict[str, CostCase] = {
    "bit_packed_mask": CostCase(bit_packed_mask, _mask, _unpacks),
    "run_length_encoding": CostCase(run_length_encoding, _mask, _repeats),
    "running_window_by_prefix_sums": CostCase(
        running_window_by_prefix_sums, _series, _window_means
    ),
    "window_aggregate": CostCase(window_aggregate, _series, _window_means),
    "finite_difference_derivative": CostCase(
        finite_difference_derivative,
        _periodic_line,
        _slopes,
        drop=("wavenumber", "x"),
    ),
    "spectral_derivative": CostCase(
        spectral_derivative, _periodic_line, _slopes, drop=("spacing", "x")
    ),
    "convolution": CostCase(convolution, _field_and_kernel, _convolved),
    "fft_convolution": CostCase(fft_convolution, _field_and_kernel, _convolved),
    "binary_search": CostCase(binary_search, _sorted_times, _positions),
    "as_of_join": CostCase(as_of_join, _two_records, _partners),
    "eigen_decomposition": CostCase(
        eigen_decomposition, _symmetric, _eigenpairs, drop=("right_side",)
    ),
    "singular_value_decomposition": CostCase(
        singular_value_decomposition, _tall, _rebuilds
    ),
    "cholesky_solve": CostCase(cholesky_solve, _symmetric, _solves),
    "radix_sort": CostCase(radix_sort, _integer_keys, _ascending),
    "sort_by_key": CostCase(sort_by_key, _real_keys, _descending),
}
