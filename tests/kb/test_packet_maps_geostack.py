"""Maps by wave packets against the sum over packets written out. It needs sesmax and
kernellib, which the `mapping` environment has."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("sesmax_experiment.mapping", reason="needs sesmax")
jax = pytest.importorskip("jax")

import jax.numpy as jnp

from geobench.kb.backends.geostack.altimeter_maps import Plane, as_observations
from geobench.kb.backends.geostack.packet_maps import (
    PacketInterpolation,
    PacketLayout,
    fit_packets,
    layout_over,
    packet_covariance,
)


@pytest.fixture(autouse=True)
def _double():
    with jax.enable_x64(True):
        yield


BOX = {"lon": [298.0, 302.0], "lat": [36.0, 40.0]}
GRID = {"lon": (299.0, 301.0, 0.5), "lat": (37.0, 39.0, 0.5)}
PLANE = Plane(np.datetime64("2017-01-10", "ns"), 300.0, 38.0)
PACKETS = [
    {"km": 150.0, "std": 0.04, "days": 5.0},
    {"km": 300.0, "std": 0.08, "days": 9.0},
]


def _taper(r: np.ndarray) -> np.ndarray:
    return np.where(np.abs(r) < 1.0, np.cos(0.5 * np.pi * r) ** 2, 0.0)


def _packets(points: np.ndarray, layout: PacketLayout) -> np.ndarray:
    """Every packet at every point (t, y, x), times its size: one column each."""
    columns = []
    low, high = (np.array(corner) for corner in layout.corners)
    for each in PACKETS:
        half = 0.5 * layout.cycles * each["km"]
        step, tau = half / layout.overlap, each["days"]
        # with closer packets the lattice starts outside, by all that reaches in
        past = half - step
        for middle in np.arange(
            layout.days[0] - tau / 2, layout.days[1] + tau / 2, tau / 2
        ):
            for y in np.arange(low[0] - past, high[0] + past + step, step):
                for x in np.arange(low[1] - past, high[1] + past + step, step):
                    away = points - np.array([middle, y, x])
                    size = each["std"] / layout.overlap * _taper(away[:, 0] / tau)
                    size = size * _taper(away[:, 1] / half) * _taper(away[:, 2] / half)
                    for k in range(layout.directions):
                        angle = np.pi * k / layout.directions
                        along = away[:, 1] * np.sin(angle) + away[:, 2] * np.cos(angle)
                        phase = 2.0 * np.pi * along / each["km"]
                        columns += [np.sqrt(2) * size * np.cos(phase)]
                        columns += [np.sqrt(2) * size * np.sin(phase)]
    return np.stack(columns, axis=-1)


def _passes(count: int = 60, seed: int = 0) -> xr.Dataset:
    rng = np.random.default_rng(seed)
    days = np.sort(rng.uniform(0.0, 6.0, count))
    time = np.datetime64("2017-01-10", "ns") + (days * 86400e9).astype(
        "timedelta64[ns]"
    )
    places = {
        "lon": ("points", rng.uniform(298.5, 301.5, count)),
        "lat": ("points", rng.uniform(36.5, 39.5, count)),
    }
    level = {"level": ("points", rng.normal(0.0, 0.2, count))}
    return xr.Dataset(level, {"time": ("points", time), **places})


@pytest.mark.parametrize("overlap", [1, 2])
def test_the_maps_are_those_of_the_best_amplitudes(overlap: int):
    # x̂ = G_* (I + Gᵀ G/σ_ε²)⁻¹ Gᵀ y/σ_ε², the fit that MIOST makes
    shape = {"directions": 2, "overlap": overlap}
    method = PacketInterpolation(
        packets=PACKETS,
        box=BOX,
        shape=shape,
        noise=0.03,
        reach=30.0,
        group=2,
        days=("2017-01-12", "2017-01-13"),
        **GRID,
    )
    passes = _passes()
    found = method(passes)

    plane = method.plane()
    margin = 30.0 + 9.0
    layout = layout_over(plane, BOX, (-margin, 2.0 + margin), **shape)
    east, north = np.meshgrid(found["lon"], found["lat"])
    places = plane.places(east.ravel(), north.ravel())
    seen = np.column_stack(
        [
            plane.days(passes["time"].values),
            plane.places(passes["lon"].values, passes["lat"].values),
        ]
    )
    matrix = _packets(seen, layout)
    hessian = np.eye(matrix.shape[1]) + matrix.T @ matrix / 0.03**2
    best = np.linalg.solve(hessian, matrix.T @ passes["level"].values / 0.03**2)
    expected = _packets(np.insert(places, 0, 1.0, axis=1), layout) @ best
    np.testing.assert_allclose(found[1].values.ravel(), expected, atol=1e-8)


def test_packets_beside_scales_are_read_as_sesmax_reads_them():
    # an amplitude of one goes the way of sesmax, without the shorter sums
    settings = {
        "packets": PACKETS,
        "box": BOX,
        "shape": {"directions": 2, "overlap": 2},
        "scales": [{"std": 0.05, "days": 6.0, "north": 400.0, "east": 300.0}],
        "noise": 0.03,
        "reach": 2.0,
        "group": 2,
        # the second solve has fewer points than the first
        "days": ("2017-01-13", "2017-01-16"),
        **GRID,
    }
    one = xr.DataArray(
        np.ones((3, 3)),
        {"lat": [35.0, 38.0, 41.0], "lon": [297.0, 300.0, 303.0]},
        ("lat", "lon"),
    )
    passes = _passes()
    found = PacketInterpolation(**settings)(passes)
    expected = PacketInterpolation(**settings, amplitude=one)(passes)
    np.testing.assert_allclose(found, expected, atol=1e-10)


def _variance(layout: PacketLayout) -> np.ndarray:
    rng = np.random.default_rng(1)
    points = np.column_stack([np.full(400, 3.0), rng.uniform(-150.0, 150.0, (400, 2))])
    std, days = (
        jnp.array([each[name] for each in PACKETS]) for name in ("std", "days")
    )
    lifetimes = np.asarray(days)
    kernel = packet_covariance([150.0, 300.0], std, lifetimes, layout)
    return np.asarray(kernel.diag(jnp.asarray(points)))


def test_closer_packets_give_an_even_variance_of_the_same_mean():
    apart, close = (
        _variance(layout_over(PLANE, BOX, (-20.0, 20.0), overlap=k)) for k in (1, 2)
    )
    np.testing.assert_allclose(close, close.mean(), rtol=1e-9)
    assert apart.max() > 2.0 * apart.min()
    np.testing.assert_allclose(apart.mean(), close.mean(), rtol=0.3)


def test_the_fit_finds_the_sizes_and_the_noise_of_its_data():
    layout = layout_over(PLANE, BOX, (-20.0, 30.0))
    std = jnp.array([each["std"] for each in PACKETS])
    days = np.array([each["days"] for each in PACKETS])
    kernel = packet_covariance([150.0, 300.0], std, days, layout)
    windows = []
    for seed in range(3):
        passes = _passes(300, seed)
        places = PLANE.places(passes["lon"].values, passes["lat"].values)
        points = jnp.asarray(np.insert(places, 0, PLANE.days(passes["time"].values), 1))
        root = np.linalg.cholesky(np.asarray(kernel.gram(points)) + 1e-10 * np.eye(300))
        draws = np.random.default_rng(10 + seed).normal(size=(2, 300))
        level = root @ draws[0] + 0.02 * draws[1]
        windows.append(passes.assign(level=("points", level)))
    start = [{**PACKETS[0], "std": 0.02}, {**PACKETS[1], "std": 0.16}]
    fit = fit_packets(
        windows,
        PLANE,
        packets=start,
        box=BOX,
        noise=0.04,
        spread=2.0,
        lifetimes=False,
        max_steps=60,
    )
    assert fit.scales == []
    found = [each["std"] for each in fit.packets]
    np.testing.assert_allclose(found, std, rtol=0.25)
    np.testing.assert_allclose(fit.noise, 0.02, rtol=0.2)
    assert [each["days"] for each in fit.packets] == [5.0, 9.0]


def test_the_fit_has_the_evidence_of_sesmax():
    # the fit computes what the packets do in place once, apart from their windows
    from sesmax_experiment.mapping import log_evidence

    passes = _passes(80)
    fit = fit_packets(
        [passes],
        PLANE,
        packets=PACKETS,
        box=BOX,
        noise=0.03,
        spread=1.0,
        shape={"overlap": 2},
        max_steps=2,
    )
    plane = dataclasses.replace(PLANE, start=passes["time"].values.min())
    window = as_observations(passes, plane, 0.03)
    layout = layout_over(
        plane, BOX, (-90.0, float(window.times.max()) + 90.0), overlap=2
    )
    kernel = packet_covariance(
        [each["km"] for each in PACKETS],
        jnp.array([each["std"] for each in fit.packets]),
        jnp.array([each["days"] for each in fit.packets]),
        layout,
        shortest=[0.5 * each["days"] for each in PACKETS],
    )
    expected = log_evidence(kernel, [window], noise=fit.noise / 0.03)
    np.testing.assert_allclose(fit.record.log_evidence, expected, rtol=1e-6)
