"""The standard plots show the numbers they are given, in the shared colours and axes,
and the scores behind them match known answers."""

from __future__ import annotations

import inspect

import matplotlib


matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import LogNorm, to_hex
from scipy import stats

from geobench.figures import standard
from geobench.figures.standard import maps, profiles, scores, series, spectra, style
from geobench.scores import calibration


LONGITUDES, LATITUDES = np.arange(-65, -54.5, 0.5), np.arange(33, 43.5, 0.5)
X, Y = np.meshgrid(LONGITUDES, LATITUDES)
HEIGHT = 0.4 * np.sin(X) * np.cos(Y / 2)
DAYS = np.datetime64("2012-01-01") + np.arange(400)


@pytest.fixture(autouse=True)
def _one_style():
    with plt.rc_context():
        style.use_style()
        yield
        plt.close("all")


def _draw(figure) -> None:
    # draws every artist, which a locator or a label that fails would stop
    figure.canvas.draw()


def _texts(ax) -> str:
    legend = ax.get_legend()
    entries = legend.get_texts() if legend else []
    return "\n".join(text.get_text() for text in [*entries, *ax.texts])


# --- the scores behind the plots ---


def test_an_honest_method_holds_the_share_it_states():
    count = 40_000
    standardised = np.random.default_rng(0).standard_normal(count)
    shares = np.array([0.1, 0.5, 0.9])
    # four standard errors of a binomial share
    room = 4 * np.sqrt(shares * (1 - shares) / count)
    assert (
        np.abs(calibration.share_inside(standardised, shares) - shares) < room
    ).all()
    # twice the stated error: ±1.645 σ holds what ±0.822 σ does
    found = calibration.share_inside(2 * standardised, np.array([0.9]))[0]
    assert found == pytest.approx(2 * stats.norm.cdf(1.6449 / 2) - 1, abs=0.01)


def test_the_error_of_a_cell_is_that_of_its_readings():
    rng = np.random.default_rng(0)
    where, errors = rng.uniform(0, 2, (2, 500)), rng.standard_normal(500)
    edges = np.array([0.0, 1.0, 2.0])
    found = calibration.rmse_by_cell(*where, errors, edges, edges)
    here = (where[0] >= 1) & (where[1] < 1)
    # rows are latitudes
    assert found[0, 1] == pytest.approx(np.sqrt(np.mean(errors[here] ** 2)))


def test_the_layers_add_up_to_the_whole_column():
    rng = np.random.default_rng(0)
    depths, edges = rng.uniform(0, 100, 600), np.array([0.0, 10.0, 50.0, 100.0, 200.0])
    errors, deviations = rng.standard_normal((3, 600)), np.full((3, 600), 0.5)
    found = calibration.scores_by_layer(depths, errors, deviations, edges)
    weights = np.histogram(depths, edges)[0][:3] / 600
    assert weights @ found.rmse[:3] ** 2 == pytest.approx(np.mean(errors**2))
    inside = np.mean(np.abs(errors) <= stats.norm.ppf(0.95) * 0.5)
    assert weights @ found.inside[:3] == pytest.approx(inside)
    np.testing.assert_allclose(found.stated[:3], 0.5)
    # nothing was read below 100 m
    assert np.isnan([found.rmse[3], found.stated[3], found.inside[3]]).all()


# --- the shared style ---


def test_every_kind_of_data_has_its_defaults_and_each_is_a_documented_function():
    assert set(standard.DEFAULTS) == {
        "any",
        "series",
        "map",
        "space-time field",
        "profile",
        "plume",
    }
    names = {name for plots in standard.DEFAULTS.values() for name in plots}
    assert len(names) == 21
    for plots in standard.DEFAULTS.values():
        for functions in plots.values():
            assert all(inspect.getdoc(function) for function in functions)


def test_a_variable_keeps_its_kind_of_scale():
    values = np.array([-1.0, 0.5, 3.0])
    around = style.VARIABLES["difference"].limits(values, keep=100)
    assert around == {"vmin": -3.0, "vmax": 3.0}
    assert style.VARIABLES["error"].limits(values, keep=100)["vmin"] == 0
    shared = style.VARIABLES["height"].limits(values, np.array([9.0, np.nan]), keep=100)
    assert shared == {"vmin": -1.0, "vmax": 9.0}


@pytest.mark.parametrize("over_image", [False, True])
@pytest.mark.parametrize("scale", ["linear", "log"])
def test_every_grid_has_major_and_minor_lines(over_image, scale):
    figure, ax = style.new_figure()
    ax.set(xscale=scale, xlim=(1, 1000), ylim=(0, 1))
    style.add_grid(ax, over_image=over_image)
    _draw(figure)
    for axis in (ax.xaxis, ax.yaxis):
        assert len(axis.get_minorticklocs()) > len(axis.get_majorticklocs()) / 2
        for ticks in (axis.get_major_ticks(), axis.get_minor_ticks()):
            assert ticks[0].gridline.get_visible()


# --- maps ---


def test_a_field_map_puts_the_first_row_in_the_south():
    figure, ax = style.new_figure()
    field = np.where(Y > 38, 1.0, 0.0)
    image = maps.field_map(ax, LONGITUDES, LATITUDES, field, "height")
    _draw(figure)
    assert image.origin == "lower"
    assert image.get_extent() == [-65.25, -54.75, 32.75, 43.25]
    assert ax.get_xlim() == (-65, -55)
    assert [t.get_text() for t in ax.get_xticklabels()][-2] == "56°W"
    # a kilometre is as long eastward as northward
    assert ax.get_aspect() == pytest.approx(1 / np.cos(np.deg2rad(38)))


def test_observations_keep_their_cells_and_their_gaps():
    _, ax = style.new_figure()
    gappy = np.where(X > -60, np.nan, HEIGHT)
    image = maps.field_map(ax, LONGITUDES, LATITUDES, gappy, "error", smooth=False)
    assert image.get_interpolation() == "none"
    assert image.get_array().mask.mean() == pytest.approx(np.isnan(gappy).mean())
    assert to_hex(ax.get_facecolor()) == style.MISSING


def test_small_and_large_height_maps_have_a_contour_every_ten_centimetres():
    _, axes = style.new_figure(1, 2)
    for ax, bar in zip(axes, (True, False), strict=True):
        maps.height_map(ax, LONGITUDES, LATITUDES, HEIGHT, bar=bar)
        lines = ax.collections[0]
        np.testing.assert_allclose(np.diff(lines.levels), 0.1)


def test_a_difference_is_signed_on_the_left_and_a_size_on_the_right():
    figure, axes = style.new_figure(1, 2)
    maps.difference_maps(axes, LONGITUDES, LATITUDES, HEIGHT, HEIGHT - 0.1)
    signed, size = (ax.images[0] for ax in axes)
    np.testing.assert_allclose(signed.get_array(), -0.1)
    np.testing.assert_allclose(size.get_array(), 0.1)
    assert signed.norm.vmin == -signed.norm.vmax
    assert (size.norm.vmin, size.norm.vmax) == (0, signed.norm.vmax)
    _draw(figure)


def test_a_prediction_and_its_spread_share_a_frame_and_a_unit():
    figure, axes = style.new_figure(2, 1)
    spread = np.full_like(HEIGHT, 0.02)
    maps.prediction_and_spread(
        axes, LONGITUDES, LATITUDES, HEIGHT, spread, "height_anomaly", largest=0.05
    )
    assert axes[0].get_xlim() == axes[1].get_xlim()
    assert axes[1].images[0].get_clim() == (0, 0.05)
    labels = [ax.get_ylabel() for ax in figure.axes[2:]]
    assert labels == ["Sea level anomaly [m]", "Standard deviation [m]"]


def test_a_coverage_map_outlines_only_what_chance_does_not_explain():
    inside = np.full_like(HEIGHT, 0.9)
    _, (calm, rough) = style.new_figure(1, 2)
    image = maps.coverage_map(calm, LONGITUDES, LATITUDES, inside, (0.8, 1.0))
    assert not calm.collections
    # white where the share is the stated one
    np.testing.assert_allclose(image.cmap(image.norm(90.0))[:3], 0.97, atol=0.01)
    inside[5:10, 5:10] = 0.4
    maps.coverage_map(rough, LONGITUDES, LATITUDES, inside, (0.8, 1.0))
    path = rough.collections[0].get_paths()[0].vertices
    assert path[:, 0].min() == pytest.approx(LONGITUDES[5] - 0.25)


def test_a_place_without_data_is_grey_and_not_white():
    _, ax = style.new_figure()
    inside = np.full_like(HEIGHT, 0.9)
    inside[0, 0] = np.nan
    image = maps.coverage_map(ax, LONGITUDES, LATITUDES, inside, (0.8, 1.0))
    assert image.get_array().mask[0, 0]
    assert to_hex(ax.get_facecolor()) == style.MISSING


def test_an_error_in_another_unit_says_so():
    figure, ax = style.new_figure()
    maps.field_map(ax, LONGITUDES, LATITUDES, HEIGHT**2, "error", unit="°C")
    assert figure.axes[1].get_ylabel() == "RMSE [°C]"


def test_the_largest_source_is_the_largest_circle_and_lies_below():
    _, ax = style.new_figure()
    rates = np.array([200.0, 1000.0, 500.0])
    where = np.array([-104.0, -103.0, -102.0]), np.array([31.0, 32.0, 33.0])
    dots = maps.source_map(ax, *where, rates, (-105, -101, 30, 34))
    np.testing.assert_allclose(dots.get_array(), [1000, 500, 200])
    np.testing.assert_allclose(dots.get_sizes(), [260, 130, 52])
    assert isinstance(dots.norm, LogNorm)


def test_land_does_not_move_the_frame():
    _, ax = style.new_figure()
    maps.frame_map(ax, (0, 4, 0, 4))
    maps.add_land(ax, [np.array([[-9.0, -9.0], [2.0, -9.0], [2.0, 2.0]])])
    assert (ax.get_xlim(), ax.get_ylim()) == ((0, 4), (0, 4))


# --- series ---


def test_a_long_gap_is_shaded_and_never_crossed():
    figure, ax = style.new_figure()
    values = np.ones(400)
    values[100:180] = np.nan
    values[300:305] = np.nan
    series.series_with_gaps(ax, DAYS, values, "Transport [Sv]")
    daily, mean = ax.lines
    assert np.isnan(daily.get_ydata()[100:180]).all()
    # the mean needs half of its 30 days
    assert np.isnan(mean.get_ydata()[120:160]).all()
    assert np.nanmax(np.abs(mean.get_ydata() - 1)) < 1e-12
    assert len(ax.patches) == 1
    assert "No data" in _texts(ax)
    _draw(figure)


def test_a_fitted_curve_says_what_its_band_holds_and_marks_doubtful_readings():
    figure, ax = style.new_figure()
    readings = np.zeros(400)
    readings[[5, 6]] = 9.0
    # a rate's band is not symmetric
    band = np.full(800, -1.0), np.full(800, 3.0)
    drawn = {"holds": "the curve", "doubtful": readings > 5}
    record = DAYS, readings
    # the curve is finer than the readings
    fine = DAYS[0] + np.arange(800) * np.timedelta64(12, "h")
    curve = np.linspace(0, 1, 800)
    series.curve_with_band(ax, record, fine, curve, band, "Gap [°C]", **drawn)
    edges = ax.collections[0].get_paths()[0].vertices[:, 1]
    assert (edges.min(), edges.max()) == (-1, 3)
    trusted, doubtful, fitted = ax.lines
    np.testing.assert_array_equal(fitted.get_xdata(), fine)
    np.testing.assert_array_equal(fitted.get_ydata(), curve)
    np.testing.assert_array_equal(doubtful.get_xdata(), DAYS[[5, 6]])
    assert len(trusted.get_xdata()) == 398
    assert "90% band of the curve" in _texts(ax)
    _draw(figure)


def test_a_fitted_curve_without_doubts_names_none():
    figure, ax = style.new_figure()
    zeros = np.zeros(400)
    band = zeros - 1, zeros + 1
    series.curve_with_band(
        ax, (DAYS, zeros), DAYS, zeros, band, "Rain [days]", holds="the rate"
    )
    assert "Doubtful" not in _texts(ax)
    _draw(figure)


def test_a_forecast_has_the_bands_of_its_normal_law():
    figure, ax = style.new_figure()
    known, ahead = slice(0, 300), slice(300, 400)
    values, mean, deviation = np.zeros(400), np.zeros(100), np.full(100, 2.0)
    series.forecast_with_bands(
        ax,
        (DAYS[known], values[known]),
        (DAYS[ahead], values[ahead]),
        DAYS[ahead],
        mean,
        deviation,
        "CO₂ [ppm]",
    )
    tops = [band.get_paths()[0].vertices[:, 1].max() for band in ax.collections]
    np.testing.assert_allclose(tops, 2 * stats.norm.ppf([0.95, 0.75]))
    assert "What came next" in _texts(ax)
    _draw(figure)


def test_only_readings_outside_the_band_are_marked():
    figure, axes = style.new_figure(2, 1)
    observed = np.zeros(400)
    observed[[10, 11, 200]] = 3.0
    observed[50] = np.nan
    ones = np.ones(400)
    chance = 0.8 * ones, 0.97 * ones
    series.coverage_series(
        axes, DAYS, observed, 0 * ones, ones, 0.9 * ones, chance, "Transport [Sv]"
    )
    np.testing.assert_array_equal(axes[0].lines[1].get_xdata(), DAYS[[10, 11, 200]])
    np.testing.assert_allclose(axes[1].lines[1].get_ydata(), 90)
    _draw(figure)


def test_scores_by_lead_start_at_zero_and_name_the_rivals():
    figure, axes = style.new_figure(2, 1, sharex=True)
    leads = np.arange(1.0, 11.0)
    inside = {0.5: np.full(10, 0.5), 0.9: np.full(10, 0.88)}
    lines = {"GP": (leads / 10, style.BLUE), "Same as today": (leads / 5, style.RED)}
    series.scores_by_lead(axes, leads, inside, lines, "CRPS [Sv]")
    assert axes[1].get_ylim()[0] == 0
    assert _texts(axes[1]).split("\n") == ["GP", "Same as today"]
    np.testing.assert_allclose(axes[0].lines[3].get_ydata(), 88)
    _draw(figure)


def test_time_runs_downwards_and_a_speed_line_has_its_slope():
    figure, ax = style.new_figure()
    field = np.sin(LONGITUDES + np.arange(100)[:, None] / 20)
    series.hovmoller(ax, LONGITUDES, DAYS[:100], field, "height_anomaly")
    bottom, top = ax.get_ylim()
    assert bottom > top
    series.add_speed_line(ax, -58.0, DAYS[10], -4.0, km_per_degree=80.0, days=60)
    line = ax.lines[-1]
    assert np.diff(line.get_xdata())[0] == pytest.approx(-3.0)
    assert np.diff(line.get_ydata())[0] == np.timedelta64(60, "D")
    assert "4 km/day\nwest" in _texts(ax)
    _draw(figure)


# --- profiles ---


def test_depth_runs_downwards_and_each_profile_has_its_mark():
    figure, ax = style.new_figure()
    depths = np.linspace(0, 1000, 30)
    field = np.repeat(20 - depths[:, None] / 60, 12, axis=1)
    times = DAYS[::34][:12]
    profiles.depth_section(ax, times, depths, field, "temperature", contours=[10])
    assert ax.get_ylim() == (1000, 0)
    np.testing.assert_array_equal(ax.lines[-1].get_xdata(), times)
    _draw(figure)


def test_a_ts_diagram_leaves_out_what_is_missing_and_draws_the_deep_first():
    figure, ax = style.new_figure()
    salinity = np.array([35.0, 36.0, np.nan, 35.5])
    temperature = np.array([4.0, 20.0, 10.0, 12.0])
    depths = np.array([1000.0, 10.0, 500.0, 300.0])

    def density(s, t):
        return 27 + 0.8 * (s - 35) - 0.2 * (t - 10)

    dots = profiles.ts_diagram(ax, salinity, temperature, depths, density)
    np.testing.assert_allclose(dots.get_array(), [1000, 300, 10])
    _draw(figure)


def test_error_by_depth_stretches_the_surface_and_keeps_every_layer():
    figure, axes = style.new_figure(1, 2, sharey=True)
    depths = np.array([10.0, 100.0, 1000.0])
    error = np.array([0.5, 0.2, 0.05])
    lines = profiles.DepthCurves(
        error,
        0 * error + 0.1,
        np.array([0.3, 0.7, 0.99]),
        0.8 * error,
        1.2 * error,
        "C0",
    )
    ticks = [0, 200, 800, 2000]
    profiles.error_by_depth(axes, depths, {"GP": lines}, ticks, "Error [g/kg]")
    _draw(figure)
    left, right = axes
    np.testing.assert_allclose(left.lines[0].get_xdata(), error)
    np.testing.assert_allclose(right.lines[0].get_xdata(), [30, 70, 99])
    # the surface is on top, and 0 to 200 m is as long as 200 to 800 m
    heights = left.transData.transform([(0, 0), (0, 200), (0, 800)])[:, 1]
    assert heights[0] - heights[1] == pytest.approx(heights[1] - heights[2])
    assert heights[0] > heights[1]
    assert left.get_xlim()[0] == 0


# --- spectra ---


def test_the_scale_above_is_the_inverse_of_the_frequency_below():
    figure, ax = style.new_figure()
    wavenumbers = np.geomspace(1e-3, 1e-1, 40)
    lines = {"DUACS": (wavenumbers, wavenumbers**-4.0, style.BLUE)}
    spectra.spectrum_lines(ax, lines, "Power [m² / (cycle/km)]")
    spectra.scale_axis(ax, "Wavelength [km]", "Wavenumber [cycle/km]", [500, 100, 20])
    _draw(figure)
    top = ax.child_axes[0]
    above = top.transData.transform([(100, 0)])[0, 0]
    below = ax.transData.transform([(0.01, 1)])[0, 0]
    assert above == pytest.approx(below)


def test_a_reference_slope_is_that_slope():
    _, ax = style.new_figure()
    ax.set(xscale="log", yscale="log")
    spectra.add_slope(ax, -5, (0.01, 0.1), 7.0)
    line = ax.lines[0]
    assert line.get_ydata()[0] == 7
    assert np.diff(np.log10(line.get_ydata()))[0] == pytest.approx(-5)


# A score that falls with both k and f: one half at k f-scaled distance 1.
WAVENUMBERS, FREQUENCIES = np.geomspace(1e-3, 0.02, 60), np.geomspace(0.02, 0.4, 50)
SCORE = 1 - 0.5 * np.maximum(WAVENUMBERS / 0.01, FREQUENCIES[:, None] / 0.1)


def test_the_resolved_scales_are_where_the_score_is_one_half():
    # one half at 100 km and at 10 days
    found = spectra.resolved_scales(WAVENUMBERS, FREQUENCIES, SCORE)
    assert found == pytest.approx((100, 10), rel=0.01)
    never = spectra.resolved_scales(WAVENUMBERS, FREQUENCIES, 0 * SCORE)
    assert np.isnan(never).all()


def test_a_finer_plane_never_leaves_the_range_of_its_values():
    rough = np.random.default_rng(0).uniform(size=(6, 8))
    axes = np.geomspace(1, 10, 8), np.geomspace(1, 5, 6)
    across, upward, fine = spectra.finer_plane(*axes, rough)
    assert fine.shape == (48, 64)
    assert rough.min() <= fine.min() and fine.max() <= rough.max()
    np.testing.assert_allclose(fine[0, 0], rough[0, 0])
    np.testing.assert_allclose((across[-1], upward[-1]), (10, 5))


def test_the_space_time_score_names_what_each_map_resolves():
    figure, axes = style.new_figure(1, 3)
    methods = {"4 altimeters": (SCORE, "#b0227f"), "SWOT": (SCORE, "#1b6fb8")}
    power = 1 / (WAVENUMBERS**2 * FREQUENCIES[:, None])
    spectra.space_time_limits(axes[0], WAVENUMBERS, FREQUENCIES, power, methods)
    spectra.space_time_scores(axes[1:], WAVENUMBERS, FREQUENCIES, methods)
    _draw(figure)
    assert "SWOT: 100 km, 10 days" in _texts(axes[0])
    # large and slow at the lower left
    for ax in axes:
        assert ax.get_xlim()[0] > ax.get_xlim()[1]
        assert ax.get_ylim()[0] > ax.get_ylim()[1]


# --- scores ---


def test_calibration_is_a_difference_from_what_is_stated():
    figure, ax = style.new_figure()
    stated = np.linspace(0, 1, 11)
    chance = stated - 0.02, stated + 0.02
    methods = {"Honest": (stated, "C0"), "Wide": (np.sqrt(stated), "C1")}
    scores.calibration_curve(ax, stated, methods, chance)
    honest, wide = ax.lines[1:]
    np.testing.assert_allclose(honest.get_ydata(), 0)
    np.testing.assert_allclose(wide.get_ydata(), 100 * (np.sqrt(stated) - stated))
    assert "overconfident" in _texts(ax)
    _draw(figure)


def test_a_density_scatter_counts_every_reading_and_writes_its_scores():
    figure, ax = style.new_figure()
    observed = np.random.default_rng(0).standard_normal(2000)
    scores.density_scatter(ax, observed, observed + 0.5, "[m]")
    text = _texts(ax)
    assert "RMSE 0.5" in text and "bias +0.5" in text and "n 2,000" in text
    # all but the outer 0.05 % at each end of either variable
    assert np.nansum(ax.collections[0].get_array()) >= 2000 - 8
    _draw(figure)


@pytest.mark.parametrize("step", [1, -1])
def test_roc_has_its_area_and_precision_its_base_rate(step):
    # diagnostix gives the rates from the lowest limit up, so falling
    figure, axes = style.new_figure(1, 2)
    # hits are the square root of false alarms: the area is two thirds
    false_alarms = np.linspace(0, 1, 2001)[::step]
    curves = {"GP": (false_alarms, np.sqrt(false_alarms), "C0")}
    scores.roc_and_precision(axes, curves, base_rate=0.2)
    assert "GP, 0.667" in _texts(axes[0])
    precision = axes[1].lines[0].get_ydata()
    assert precision[-1] == pytest.approx(0.2)
    # H π / (H π + F (1 − π)) at F = 1/4, H = 1/2
    quarter = np.argmin(np.abs(axes[1].lines[0].get_xdata() - 0.5))
    assert precision[quarter] == pytest.approx(0.1 / (0.1 + 0.2), rel=1e-3)
    _draw(figure)


def test_the_largest_sources_make_up_their_share():
    figure, ax = style.new_figure()
    sizes = np.array([6.0, 1.0, 1.0, 1.0, 1.0])
    assert scores.exceedance(ax, sizes, "Emission rate [kg/h]") == pytest.approx(0.6)
    np.testing.assert_allclose(ax.lines[0].get_ydata()[[0, -1]], [0.2, 1])
    assert "60%" in _texts(ax)
    _draw(figure)
