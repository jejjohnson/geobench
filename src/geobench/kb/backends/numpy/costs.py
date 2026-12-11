"""The strategies the knowledge base's cost claims are measured on, each as its NumPy
notation states it, with the inputs a size calls for and a check of the output.

Where the backend already runs a strategy (the detection tests, the fluxes), the case
times the backend's own step."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import scipy.fft
import scipy.linalg
import scipy.ndimage

from geobench.kb.backends.numpy import detection, methane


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


# --- second batch: detection and flux, the backend's own steps ---

# A cell is this many background standard deviations above the median in a plume.
PLUME_EXCESS = 6.0
# The share of cells a plume covers in a scene that holds one.
PLUME_SHARE = 0.05
# Column mass in a plume cell, and the wind and cell size the fluxes use.
PLUME_MASS = 0.002
WIND_SPEED = 3.0
CELL_SIZE = 30.0


def _plume_mask(side: int) -> np.ndarray:
    width = max(2, int(side * np.sqrt(PLUME_SHARE)))
    mask = np.zeros((side, side), bool)
    mask[:width, :width] = True
    return mask


def _detection_scene(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    side = int(np.sqrt(_size(sizes, "P")))
    field = rng.standard_normal((side, side))
    # a square plume well above the noise, so each test has something to find
    field[_plume_mask(side)] += PLUME_EXCESS
    found = {"field": field, "false_alarm_rate": 0.01}
    if "S" in sizes:
        found["draws"] = _size(sizes, "S")
    return found


def _connected_excess_uncached(
    field: np.ndarray, false_alarm_rate: float, draws: int
) -> bool:
    # the limit is cached per shape; the claim counts its S noise fields every time
    detection.null_size_limit.cache_clear()
    return detection.connected_excess_test(field, false_alarm_rate, draws=draws)


def _found(inputs: Inputs, detected: bool) -> bool:
    return detected is True


def _uniform_plume(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    side = int(np.sqrt(_size(sizes, "P")))
    mask = _plume_mask(side)
    # Ω = Ω₀ in the plume and 0 outside: the fluxes have closed forms
    return {
        "column_mass": PLUME_MASS * mask,
        "mask": mask,
        "wind_speed": WIND_SPEED,
        "cell_size": CELL_SIZE,
    }


def _plume_width(inputs: Inputs) -> int:
    return int(inputs["mask"].sum(axis=1).max())


def _ime(inputs: Inputs, found: tuple[float, float]) -> bool:
    # Q = U Ω₀ w² h² / (w h) = U Ω₀ w h for a square plume of w cells a side
    expected = WIND_SPEED * PLUME_MASS * _plume_width(inputs) * CELL_SIZE
    return bool(np.isclose(found[0], expected))


def _csf(inputs: Inputs, found: tuple[float, np.ndarray]) -> bool:
    # every transect crosses w cells of Ω₀: λ = Ω₀ w h, Q = U λ
    expected = WIND_SPEED * PLUME_MASS * _plume_width(inputs) * CELL_SIZE
    return bool(np.isclose(found[0], expected))


# --- second batch: tables, sets and counts ---


def binned_detection_fraction(
    predictor: np.ndarray, outcome: np.ndarray, bins: np.ndarray
) -> np.ndarray:
    """The share of detections in each bin of the predictor.

    Examples:
        >>> predictor = np.array([0.1, 0.2, 0.7])
        >>> outcome = np.array([1, 0, 1])
        >>> bins = np.array([0.0, 0.5, 1.0])
        >>> binned_detection_fraction(predictor, outcome, bins).tolist()
        [0.5, 1.0]
    """
    counts = np.histogram(predictor, bins)[0]
    hits = np.histogram(predictor[outcome == 1], bins)[0]
    return hits / counts


def _detections(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    count = _size(sizes, "n")
    predictor = rng.random(count)
    outcome = (rng.random(count) < predictor).astype(np.int64)
    return {"predictor": predictor, "outcome": outcome, "bins": np.linspace(0, 1, 21)}


def _fractions(inputs: Inputs, fraction: np.ndarray) -> bool:
    which = np.searchsorted(inputs["bins"], inputs["predictor"], side="right") - 1
    expected = [
        inputs["outcome"][which == k].mean() for k in range(len(inputs["bins"]) - 1)
    ]
    return bool(np.allclose(fraction, expected))


def exact_distinct_count(values: np.ndarray) -> int:
    """The number of distinct values, by sorting them.

    Examples:
        >>> exact_distinct_count(np.array([3, 1, 3, 2]))
        3
    """
    return len(np.unique(values))


def _repeated_values(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    count = _size(sizes, "n")
    return {"values": rng.integers(0, max(1, count // 2), count)}


def _distinct(inputs: Inputs, distinct: int) -> bool:
    return distinct == len(set(inputs["values"].tolist()))


def exact_membership(keys: np.ndarray, queries: np.ndarray) -> list[bool]:
    """Whether each query is among the keys, by a set of the keys themselves.

    Examples:
        >>> exact_membership(np.array([1, 2]), np.array([2, 3]))
        [True, False]
    """
    stored = set(keys.tolist())
    return [query in stored for query in queries.tolist()]


def _keys_and_queries(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    stored = _size(sizes, "n")
    asked = _size(sizes, "m")
    keys = rng.integers(0, 2 * stored, stored)
    return {"keys": keys, "queries": rng.integers(0, 2 * stored, asked)}


def _members(inputs: Inputs, present: list[bool]) -> bool:
    expected = np.isin(inputs["queries"], inputs["keys"])
    return present == expected.tolist()


# A prime above every key, and the bits each stored key is given.
BLOOM_PRIME = 2**31 - 1
BLOOM_BITS_PER_KEY = 10
BLOOM_HASHES = 7


def bloom_filter_membership(
    bits: bytearray, hashes: list[Callable[[int], int]], size: int, queries: np.ndarray
) -> list[bool]:
    """Whether each query may be among the keys: every one of its k bits is set.

    Examples:
        >>> hashes = [lambda v: v, lambda v: 2 * v]
        >>> bits = bytearray([0, 1, 1, 0])
        >>> bloom_filter_membership(bits, hashes, 4, np.array([1, 3]))
        [True, False]
    """
    return [all(bits[h(value) % size] for h in hashes) for value in queries.tolist()]


def _bloom(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    stored = _size(sizes, "n")
    size = BLOOM_BITS_PER_KEY * stored
    # hᵢ(v) = (aᵢ v + bᵢ) mod p
    factors = rng.integers(1, BLOOM_PRIME, (BLOOM_HASHES, 2))
    hashes = [
        lambda value, a=int(a), b=int(b): (a * value + b) % BLOOM_PRIME
        for a, b in factors
    ]
    keys = rng.integers(0, BLOOM_PRIME, stored)
    flags = np.zeros(size, np.uint8)
    for a, b in factors:
        flags[((a * keys + b) % BLOOM_PRIME) % size] = 1
    return {
        "bits": bytearray(flags.tobytes()),
        "hashes": hashes,
        "size": size,
        "queries": rng.integers(0, BLOOM_PRIME, _size(sizes, "m")),
        "keys": keys,
    }


def _no_false_negatives(inputs: Inputs, maybe: list[bool]) -> bool:
    stored = bloom_filter_membership(
        inputs["bits"], inputs["hashes"], inputs["size"], inputs["keys"]
    )
    # random queries are almost never keys: what passes is a false positive
    false_positives = np.mean(maybe)
    return all(stored) and false_positives < 0.02


def sample_mean(values: np.ndarray) -> float:
    """x̄ = (1/n) ∑ xᵢ.

    Examples:
        >>> sample_mean(np.array([1.0, 2.0, 6.0]))
        3.0
    """
    return float(values.mean())


def _real_values(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    return {"values": rng.random(_size(sizes, "n"))}


def _mean_is(inputs: Inputs, mean: float) -> bool:
    return bool(
        np.isclose(mean, sum(inputs["values"].tolist()) / inputs["values"].size)
    )


# --- second batch: geophysical fields ---

GRAVITY = 9.81
CORIOLIS = 1.0e-4


def f_plane_geostrophy(
    height: np.ndarray, spacing_y: float, spacing_x: float
) -> tuple[np.ndarray, np.ndarray]:
    """u = −(g/f) ∂η/∂y, v = (g/f) ∂η/∂x on an f-plane.

    Examples:
        >>> u, v = f_plane_geostrophy(np.ones((3, 3)), 1.0, 1.0)
        >>> float(abs(u).max()), float(abs(v).max())
        (0.0, 0.0)
    """
    slope_y, slope_x = np.gradient(height, spacing_y, spacing_x)
    u = -GRAVITY / CORIOLIS * slope_y
    v = GRAVITY / CORIOLIS * slope_x
    return u, v


def _sea_level(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    side = int(np.sqrt(_size(sizes, "N")))
    rows, columns = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    # η = a y + b x: a plane, whose geostrophic currents are uniform
    slope = rng.standard_normal(2) * 1.0e-6
    height = slope[0] * rows * 1.0e4 + slope[1] * columns * 1.0e4
    return {"height": height, "spacing_y": 1.0e4, "spacing_x": 1.0e4, "slope": slope}


def _uniform_currents(inputs: Inputs, currents: tuple[np.ndarray, np.ndarray]) -> bool:
    u, v = currents
    slope_y, slope_x = inputs["slope"]
    u_ok = np.allclose(u, -GRAVITY / CORIOLIS * slope_y)
    v_ok = np.allclose(v, GRAVITY / CORIOLIS * slope_x)
    return bool(u_ok and v_ok)


def overlap_tracking(labels: np.ndarray, kmax: int) -> list[np.ndarray]:
    """Each object's partner in the step before: the one it shares most cells with.

    Each step's overlap matrix is held only while its links are read from it.

    Examples:
        >>> steps = np.array([[0, 0, 1, 1], [1, 1, 0, 0]])
        >>> overlap_tracking(steps, 2)[0].tolist()
        [1, 0]
    """
    links = []
    for previous, current in itertools.pairwise(labels):
        # Oᵢⱼ = #{cells in object i before and object j now}
        overlap = np.bincount(
            previous.ravel() * kmax + current.ravel(), minlength=kmax * kmax
        ).reshape(kmax, kmax)
        # partner of j = argmaxᵢ Oᵢⱼ
        links.append(overlap.argmax(axis=0))
    return links


def _labelled_steps(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    steps = _size(sizes, "T") + 1
    kmax = _size(sizes, "E") + 1
    return {"labels": rng.integers(0, kmax, (steps, _size(sizes, "N"))), "kmax": kmax}


def _overlaps(inputs: Inputs, links: list[np.ndarray]) -> bool:
    labels = inputs["labels"]
    first = np.zeros((inputs["kmax"], inputs["kmax"]), np.int64)
    for before, after in zip(labels[0], labels[1], strict=True):
        first[before, after] += 1
    return len(links) == len(labels) - 1 and bool(
        np.array_equal(first.argmax(axis=0), links[0])
    )


def semi_lagrangian_advection(
    field: np.ndarray, departure_points: np.ndarray, steps: int
) -> np.ndarray:
    """T steps of q(x, t + h) = q(x − u h, t), cubic at the departure points.

    Examples:
        >>> field = np.arange(16.0).reshape(4, 4)
        >>> grid = np.indices(field.shape).astype(float)
        >>> bool(np.allclose(semi_lagrangian_advection(field, grid, 2), field))
        True
    """
    for _ in range(steps):
        field = scipy.ndimage.map_coordinates(
            field, departure_points, order=3, mode="nearest"
        )
    return field


def _advected(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    side = int(np.sqrt(_size(sizes, "P")))
    grid = np.indices((side, side)).astype(float)
    # departure points one cell upstream in x: each step shifts the field by a cell
    departure = grid.copy()
    departure[1] -= 1.0
    return {
        "field": rng.standard_normal((side, side)),
        "departure_points": departure,
        "steps": _size(sizes, "T"),
    }


def _shifted(inputs: Inputs, field: np.ndarray) -> bool:
    shift = inputs["steps"]
    expected = inputs["field"][:, :-shift] if shift else inputs["field"]
    return bool(np.allclose(field[:, shift:], expected))


# --- second batch: least squares ---


def ordinary_least_squares(features: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """β̂ = argmin ‖X β − y‖², by LAPACK's SVD-based least squares.

    Examples:
        >>> X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        >>> bool(np.allclose(ordinary_least_squares(X, X @ [2.0, 3.0]), [2.0, 3.0]))
        True
    """
    weights, _, _, _ = np.linalg.lstsq(features, targets, rcond=None)
    return weights


def tikhonov_regularisation(
    matrix: np.ndarray, observed: np.ndarray, penalty: float
) -> np.ndarray:
    """x̂ = (Aᵀ A + λ² I)⁻¹ Aᵀ y, through the normal matrix.

    Examples:
        >>> A = np.eye(2)
        >>> tikhonov_regularisation(A, np.array([2.0, 4.0]), 1.0).tolist()
        [1.0, 2.0]
    """
    columns = matrix.shape[1]
    normal = matrix.T @ matrix + penalty**2 * np.eye(columns)
    return np.linalg.solve(normal, matrix.T @ observed)


def truncated_svd_solve(
    matrix: np.ndarray, observed: np.ndarray, kept: int
) -> np.ndarray:
    """x̂ = ∑ₖ (uₖᵀ y / sₖ) vₖ over the k largest singular values.

    Examples:
        >>> A = np.diag([2.0, 1.0])
        >>> truncated_svd_solve(A, np.array([2.0, 5.0]), 1).tolist()
        [1.0, 0.0]
    """
    left, stretch, patterns = np.linalg.svd(matrix, full_matrices=False)
    return (left[:, :kept].T @ observed / stretch[:kept]) @ patterns[:kept]


def _regression(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    rows = _size(sizes, "n")
    columns = _size(sizes, "p")
    features = rng.standard_normal((rows, columns))
    weights = rng.standard_normal(columns)
    return {"features": features, "targets": features @ weights, "weights": weights}


def _recovers(inputs: Inputs, weights: np.ndarray) -> bool:
    return bool(np.allclose(weights, inputs["weights"]))


def _inverse_problem(sizes: Mapping[str, float], rng: np.random.Generator) -> Inputs:
    rows = _size(sizes, "m")
    columns = _size(sizes, "n")
    matrix = rng.standard_normal((rows, columns))
    return {
        "matrix": matrix,
        "observed": matrix @ rng.standard_normal(columns),
        "penalty": 1.0,
        "kept": columns // 2,
    }


def _tikhonov_solves(inputs: Inputs, estimate: np.ndarray) -> bool:
    # the same x̂ as least squares on [A; λ I] x = [y; 0]
    columns = inputs["matrix"].shape[1]
    stacked = np.vstack([inputs["matrix"], inputs["penalty"] * np.eye(columns)])
    right = np.concatenate([inputs["observed"], np.zeros(columns)])
    expected, _, _, _ = np.linalg.lstsq(stacked, right, rcond=None)
    return bool(np.allclose(estimate, expected))


def _truncated_solves(inputs: Inputs, estimate: np.ndarray) -> bool:
    # A⁺ₖ y, from the pseudo-inverse of the rank-k part of A
    left, stretch, patterns = np.linalg.svd(inputs["matrix"], full_matrices=False)
    kept = inputs["kept"]
    rank_k = (left[:, :kept] * stretch[:kept]) @ patterns[:kept]
    expected = np.linalg.pinv(rank_k, rcond=1e-10) @ inputs["observed"]
    return bool(np.allclose(estimate, expected))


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
    # --- second batch ---
    "peak_exceedance_test": CostCase(
        detection.peak_exceedance_test, _detection_scene, _found
    ),
    "connected_excess_test": CostCase(
        _connected_excess_uncached, _detection_scene, _found
    ),
    "ime_flux": CostCase(methane.ime_flux, _uniform_plume, _ime),
    "cross_sectional_flux": CostCase(
        methane.cross_sectional_flux, _uniform_plume, _csf
    ),
    "binned_detection_fraction": CostCase(
        binned_detection_fraction, _detections, _fractions
    ),
    "exact_distinct_count": CostCase(exact_distinct_count, _repeated_values, _distinct),
    "exact_membership": CostCase(exact_membership, _keys_and_queries, _members),
    "bloom_filter_membership": CostCase(
        bloom_filter_membership, _bloom, _no_false_negatives, drop=("keys",)
    ),
    "sample_mean": CostCase(sample_mean, _real_values, _mean_is),
    "f_plane_geostrophy": CostCase(
        f_plane_geostrophy, _sea_level, _uniform_currents, drop=("slope",)
    ),
    "overlap_tracking": CostCase(overlap_tracking, _labelled_steps, _overlaps),
    "semi_lagrangian_advection": CostCase(
        semi_lagrangian_advection, _advected, _shifted
    ),
    "ordinary_least_squares": CostCase(
        ordinary_least_squares, _regression, _recovers, drop=("weights",)
    ),
    "tikhonov_regularisation": CostCase(
        tikhonov_regularisation, _inverse_problem, _tikhonov_solves, drop=("kept",)
    ),
    "truncated_svd_solve": CostCase(
        truncated_svd_solve, _inverse_problem, _truncated_solves, drop=("penalty",)
    ),
}
