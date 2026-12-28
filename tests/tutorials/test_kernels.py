"""The tutorials' kernels and regressions, against closed forms and slow versions."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist
from scipy.special import gamma, kv
from scipy.stats import multivariate_normal

from geobench.tutorials.kernels import (
    KERNELS,
    GaussianProcess,
    KernelComponents,
    KernelRidge,
    kernel_ridge,
    matern,
    rbf,
    solve_ridge,
    squared_distances,
    standardise,
    typical_distance,
    yearly_waves,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def line(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return KERNELS["matern32"](a, b, 1.5)


def test_distances_and_the_rbf_are_scipys(rng: np.random.Generator) -> None:
    a, b = rng.normal(size=(5, 3)), rng.normal(size=(4, 3))
    np.testing.assert_allclose(squared_distances(a, b), cdist(a, b) ** 2)
    np.testing.assert_allclose(rbf(a, b, 0.7), np.exp(-(cdist(a, b) ** 2) / 0.98))
    assert typical_distance(a) == pytest.approx(np.median(pdist(a)))
    # round-off never makes the square of a distance negative
    assert (squared_distances(1e6 + a, 1e6 + a) >= 0).all()


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_matern_is_the_bessel_form(nu: float) -> None:
    distance = np.array([0.1, 1.0, 4.0])
    scaled = np.sqrt(2 * nu) * distance / 1.3
    expected = 2 ** (1 - nu) / gamma(nu) * scaled**nu * kv(nu, scaled)
    np.testing.assert_allclose(matern(distance, 1.3, nu), expected)
    assert matern(np.zeros(1), 1.3, nu) == 1


def test_matern_has_no_other_short_form() -> None:
    with pytest.raises(KeyError):
        matern(np.ones(1), 1.0, nu=1.0)


@pytest.mark.parametrize("name", list(KERNELS))
def test_every_kernel_is_a_covariance(name: str) -> None:
    x = np.linspace(-1, 1, 7)
    more = (2.0,) if name == "rq" else ()
    gram = KERNELS[name](x, x, 0.8, *more)
    np.testing.assert_allclose(gram, gram.T)
    assert np.linalg.eigvalsh(gram).min() > -1e-10
    if name not in ("linear", "cubic"):
        np.testing.assert_allclose(np.diag(gram), 1)


def test_named_kernels_at_one_distance() -> None:
    a, b = np.zeros(1), np.array([0.5])
    expected = {
        "rbf": np.exp(-0.125),
        "matern12": np.exp(-0.5),
        "periodic": np.exp(-2.0),
        "linear": 1.0,
        "cubic": 1.0,
    }
    for name, value in expected.items():
        assert KERNELS[name](a, b, 1.0)[0, 0] == pytest.approx(value)
    assert KERNELS["rq"](a, b, 1.0, 1.0)[0, 0] == pytest.approx(1 / 1.125)


def test_kernel_ridge_with_dot_products_is_ridge_regression(
    rng: np.random.Generator,
) -> None:
    x, y, new = rng.normal(size=(20, 3)), rng.normal(size=20), rng.normal(size=(4, 3))
    z, asked = standardise(x, new)
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(z.std(0), 1)
    weights = np.linalg.solve(z.T @ z + 0.3 * np.eye(3), z.T @ (y - y.mean()))
    guess = kernel_ridge(x, y, new, lambda a, b: a @ b.T, 0.3)
    np.testing.assert_allclose(guess, y.mean() + asked @ weights)


def test_solve_ridge_takes_several_targets(rng: np.random.Generator) -> None:
    root, targets = rng.normal(size=(4, 4)), rng.normal(size=(4, 2))
    matrix = root @ root.T
    weights = solve_ridge(matrix, targets, 0.5)
    np.testing.assert_allclose((matrix + 0.5 * np.eye(4)) @ weights, targets)


def refit(x: np.ndarray, y: np.ndarray, ratio: float) -> np.ndarray:
    """The error at each reading, by fitting again without it."""
    kept = [np.delete(np.arange(len(x)), i) for i in range(len(x))]
    return np.array(
        [
            y[i] - KernelRidge(line, x[k], y[k], ratio)(x[[i]])[0]
            for i, k in enumerate(kept)
        ]
    )


def test_kernel_ridge_leaves_out_a_reading_without_a_new_fit(
    rng: np.random.Generator,
) -> None:
    x, y = np.sort(rng.uniform(0, 5, 8)), rng.normal(3, 1, 8)
    model = KernelRidge(line, x, y, 0.2)
    np.testing.assert_allclose(model.left_out, refit(x, y, 0.2))
    assert model.noise == pytest.approx(model.size * np.sqrt(0.2))

    # the size is where the readings are most likely
    def fit(size: float) -> float:
        covariance = size**2 * (line(x, x) + 0.2 * np.eye(8))
        return multivariate_normal(np.full(8, y.mean()), covariance).logpdf(y)

    best = fit(model.size)
    assert best > max(fit(0.99 * model.size), fit(1.01 * model.size))


def test_gaussian_process_matches_its_definition(rng: np.random.Generator) -> None:
    x, y, new = np.arange(6.0), rng.normal(size=6), np.array([0.5, 9.0])
    model = GaussianProcess(line, x, y, 0.4)
    covariance = line(x, x) + 0.16 * np.eye(6)
    normal = multivariate_normal(np.full(6, y.mean()), covariance)
    assert model.evidence == pytest.approx(normal.logpdf(y))

    mean, spread = model(new)
    gain = line(new, x) @ np.linalg.inv(covariance)
    np.testing.assert_allclose(mean, y.mean() + gain @ (y - y.mean()))
    known = np.diag(gain @ line(x, new))
    np.testing.assert_allclose(spread**2, 1.16 - known)

    error, size = model.left_out
    np.testing.assert_allclose(error, refit(x, y, 0.16))
    alone = [
        GaussianProcess(line, np.delete(x, i), np.delete(y, i), 0.4)(x[[i]])[1][0]
        for i in range(6)
    ]
    np.testing.assert_allclose(size, alone)


def test_components_without_a_length_are_pca(rng: np.random.Generator) -> None:
    rows = rng.normal(size=(12, 3)) * [3.0, 2.0, 1.0]
    model = KernelComponents(rows, 3)
    centred = rows - rows.mean(0)
    values = np.linalg.svd(centred, compute_uv=False) ** 2
    np.testing.assert_allclose(model.values, values)
    np.testing.assert_allclose(model.share, values / values.sum())
    np.testing.assert_allclose(cdist(model.scores, model.scores), cdist(rows, rows))


@pytest.mark.parametrize("length", [None, 1.0])
def test_components_place_old_rows_where_they_were(
    rng: np.random.Generator, length: float | None
) -> None:
    rows = rng.normal(size=(12, 3))
    model = KernelComponents(rows, 2, length)
    np.testing.assert_allclose(model(rows), model.scores, atol=1e-10)
    np.testing.assert_allclose(model.vectors.T @ model.vectors, np.eye(2), atol=1e-12)


def test_yearly_waves_come_back_every_year() -> None:
    columns = yearly_waves(np.array([0.0, 0.25, 1.0]))
    np.testing.assert_allclose(columns[0], [1, 1, 0, 1, 0])
    np.testing.assert_allclose(columns[1], [1, 0, 1, -1, 0], atol=1e-12)
    np.testing.assert_allclose(columns[2], columns[0], atol=1e-12)
