"""An interactive figure gives back the data it holds; a compact PNG keeps its look."""

from __future__ import annotations

import io

import numpy as np
import pytest

from geobench.figures.compact import save_compact_png
from geobench.figures.interactive import colour_scale, read_figure, write_figure
from geobench.figures.mapping import mapping_figures


FIELD = np.array([[1.0, 2.5, np.nan], [4.0, 5.0, 7.0]])
DAYS = np.array([735964.0, 735965.0, 736999.0])


def _map(**settings) -> dict:
    ends = np.array([0.0, 2.0])
    layers = [
        {"kind": "field", "values": FIELD, "x": ends, "y": ends / 2, "name": "a"},
        {"kind": "dots", "x": DAYS, "y": DAYS, "values": DAYS, "name": "b"},
    ]
    scale = colour_scale("inferno", 1, 7, "°C")
    panel = {"title": "One", "line": "", "scale": scale, "layers": layers}
    return {"kind": "maps", "panels": [panel], "box": [0, 2, 0, 1], **settings}


def test_a_figure_gives_back_its_arrays(tmp_path):
    write_figure(tmp_path / "deeper" / "a.html", "A < B", "a note", **_map())
    figure = read_figure(tmp_path / "deeper" / "a.html")
    assert figure["title"] == "A < B"
    field, dots = figure["panels"][0]["layers"]
    # half a step of 1/4,096 of the range, which is 6
    np.testing.assert_allclose(field["values"], FIELD, atol=6 / 4096 / 2)
    np.testing.assert_array_equal(dots["x"], DAYS)


def test_an_array_that_never_changes_or_is_all_missing_comes_back(tmp_path):
    figure = _map()
    figure["panels"][0]["layers"][0]["values"] = np.full((2, 3), 0.5)
    figure["panels"][0]["layers"][1]["values"] = np.full(3, np.nan)
    write_figure(tmp_path / "a.html", "t", "n", **figure)
    field, dots = read_figure(tmp_path / "a.html")["panels"][0]["layers"]
    np.testing.assert_array_equal(field["values"], np.full((2, 3), 0.5))
    assert np.isnan(dots["values"]).all()


@pytest.mark.parametrize("values", [[], [1.0], [np.nan], [1.0, np.nan]])
def test_a_layer_of_few_dots_comes_back(tmp_path, values):
    figure = _map()
    figure["panels"][0]["layers"][1]["values"] = np.array(values)
    write_figure(tmp_path / "a.html", "t", "n", **figure)
    dots = read_figure(tmp_path / "a.html")["panels"][0]["layers"][1]
    np.testing.assert_array_equal(dots["values"], values)


def test_the_values_of_an_exact_layer_come_back_as_they_are(tmp_path):
    # a value far from the others would leave these a step of 0.24
    exact = np.array([[0.1, 0.2, np.nan], [0.3, 0.4, -1000.0]], dtype=np.float32)
    figure = _map()
    figure["panels"][0]["layers"][0] |= {"values": exact, "exact": True}
    write_figure(tmp_path / "a.html", "t", "n", **figure)
    found = read_figure(tmp_path / "a.html")["panels"][0]["layers"][0]["values"]
    np.testing.assert_array_equal(found, exact)


def test_an_outline_keeps_its_ends_and_loses_what_no_one_can_see(tmp_path):
    ring = np.array([[0, 0], [1e-5, 0], [1, 0], [1, 1], [np.nan, np.nan], [2, 1]])
    write_figure(tmp_path / "a.html", "t", "n", **_map(outline=ring))
    found = read_figure(tmp_path / "a.html")["outline"]
    np.testing.assert_allclose(found, ring[[0, 2, 3, 4, 5]], atol=2 / 65534)


def test_the_same_figure_is_the_same_file(tmp_path):
    for name in ("a.html", "b.html"):
        write_figure(tmp_path / name, "t", "n", **_map())
    assert (tmp_path / "a.html").read_bytes() == (tmp_path / "b.html").read_bytes()


def test_a_compact_png_is_smaller_and_looks_the_same(tmp_path):
    figures = pytest.importorskip("matplotlib.figure")
    image = pytest.importorskip("PIL.Image")
    figure = figures.Figure(figsize=(4, 3))
    x, y = np.meshgrid(np.linspace(0, 3, 90), np.linspace(0, 3, 90))
    figure.subplots().imshow(np.sin(x * y), cmap="inferno", interpolation="bicubic")
    full = io.BytesIO()
    figure.savefig(full, format="png", facecolor="white", dpi=100)
    save_compact_png(figure, tmp_path / "a.png", dpi=100)
    assert (tmp_path / "a.png").stat().st_size < 0.7 * len(full.getvalue())

    before = np.asarray(image.open(full).convert("RGB")).astype(float)
    after = np.asarray(image.open(tmp_path / "a.png").convert("RGB")).astype(float)
    white = (before == 255).all(axis=-1)
    assert (after[white] == 255).all()
    # dithering moves single pixels, not the average of a block of 10 by 10
    blocks = (before - after)[:300, :400].reshape(30, 10, 40, 10, 3).mean(axis=(1, 3))
    assert np.abs(blocks).max() < 6


# --- the four figures of a mapping method ---

DAYS_SCORED = 42


@pytest.fixture(scope="module")
def mapped() -> dict:
    """A smooth map of a made-up sea, with a score that falls to small, fast scales."""
    rng = np.random.default_rng(0)
    longitudes, latitudes = np.linspace(296, 304, 81), np.linspace(34, 42, 81)
    phase = rng.uniform(0, 2 * np.pi, (DAYS_SCORED, 1, 1))
    truth = 0.4 * np.sin(2.1 * longitudes + 1.3 * latitudes[:, None] + phase)
    truth = truth + 0.02 * rng.normal(size=truth.shape)
    maps = 0.8 * truth + 0.05
    # frequencies evenly spaced, as those of a Fourier transform
    wavelengths, periods = 8.1 / np.arange(1, 41), 42 / np.arange(1, 22)
    score = 1.2 - 1.4 / wavelengths[:, None] - 8.0 / periods
    return {
        "title": "Made-up maps",
        "maps": maps,
        "truth": truth,
        "rmse": np.sqrt(np.mean((maps - truth) ** 2, axis=0)),
        "score": score,
        "longitudes": longitudes,
        "latitudes": latitudes,
        "dates": np.datetime64("2012-10-22") + np.arange(DAYS_SCORED),
        "wavelengths": wavelengths,
        "periods": periods,
        "resolved": (2.75, 15.7),
        "day": 3,
    }


@pytest.fixture(scope="module")
def drawn(mapped, tmp_path_factory):
    pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")
    return mapping_figures(tmp_path_factory.mktemp("figures") / "new", **mapped)


def test_a_method_has_four_light_figures(drawn):
    names = ["maps", "error", "rmse", "score"]
    expected = [f"{n}.{kind}" for kind in ("png", "html") for n in names]
    assert [path.name for path in drawn] == expected
    assert all(0 < path.stat().st_size < 1e6 for path in drawn)


def test_the_figures_of_a_method_give_back_its_arrays(drawn, mapped):
    folder = drawn[0].parent
    day_map, day_truth = mapped["maps"][3], mapped["truth"][3]
    panels = read_figure(folder / "maps.html")["panels"]
    held = [panel["layers"][0]["values"] for panel in panels]
    (error,) = read_figure(folder / "error.html")["panels"]
    (rmse,) = read_figure(folder / "rmse.html")["panels"]
    held += [error["layers"][0]["values"], rmse["layers"][0]["values"]]
    given = (day_map, day_truth, day_map - day_truth, mapped["rmse"])
    for found, expected in zip(held, given, strict=True):
        step = np.ptp(expected) / 4096
        np.testing.assert_allclose(found, expected, atol=0.51 * step)

    # the score comes back with increasing scales, and with its values below 0
    (panel,) = read_figure(folder / "score.html")["panels"]
    field = panel["layers"][0]
    expected = mapped["score"][::-1, ::-1].T
    assert expected.min() < 0 == panel["scale"]["low"]
    np.testing.assert_array_equal(field["values"], expected.astype(np.float32))
    np.testing.assert_allclose(10 ** field["x"], mapped["wavelengths"][::-1], rtol=1e-4)
    np.testing.assert_allclose(10 ** field["y"], mapped["periods"][::-1], rtol=1e-4)


def test_the_colours_of_the_figures_can_be_compared(drawn):
    folder = drawn[0].parent
    one, other = (p["scale"] for p in read_figure(folder / "maps.html")["panels"])
    assert one == other
    (error,) = read_figure(folder / "error.html")["panels"]
    assert error["scale"]["low"] == -error["scale"]["high"] < 0


def test_the_score_has_its_contour_and_the_scales_on_it(drawn, mapped):
    (panel,) = read_figure(drawn[0].parent / "score.html")["panels"]
    _, contour, wavelength, period = panel["layers"]
    x, y = 10 ** contour["x"], 10 ** contour["y"]
    known = np.isfinite(x)
    # 1.2 − 1.4 / x − 8 / y = 0.5, a plane in frequency
    np.testing.assert_allclose(1.4 / x[known] + 8 / y[known], 0.7, rtol=1e-3)
    np.testing.assert_allclose(10 ** np.array(wavelength["x"]), 2.75)
    np.testing.assert_allclose(10 ** np.array(period["y"]), 15.7)


@pytest.mark.parametrize("score", [0.9, 0.1, np.nan])
def test_a_scale_that_is_not_resolved_has_no_line(tmp_path, mapped, score):
    pytest.importorskip("matplotlib")
    flat = np.full_like(mapped["score"], score)
    flat[0, 0] += 0.01
    given = {**mapped, "score": flat, "resolved": (np.nan, np.nan)}
    mapping_figures(tmp_path, **given)
    figure = read_figure(tmp_path / "score.html")
    assert [layer["kind"] for layer in figure["panels"][0]["layers"]] == ["field"]
    assert "not crossed" in figure["note"]


def test_a_perfect_map_has_figures_with_two_ends_to_each_scale(tmp_path, mapped):
    pytest.importorskip("matplotlib")
    given = {**mapped, "maps": mapped["truth"], "rmse": np.zeros((81, 81))}
    mapping_figures(tmp_path, **given)
    for name in ("error", "rmse"):
        (panel,) = read_figure(tmp_path / f"{name}.html")["panels"]
        assert panel["scale"]["low"] < panel["scale"]["high"]


def test_a_map_from_north_to_south_is_turned(tmp_path, mapped):
    pytest.importorskip("matplotlib")
    turned = {
        name: mapped[name][..., ::-1, :] for name in ("maps", "truth", "rmse")
    } | {"latitudes": mapped["latitudes"][::-1]}
    mapping_figures(tmp_path, **{**mapped, **turned})
    (panel,) = read_figure(tmp_path / "rmse.html")["panels"]
    np.testing.assert_allclose(panel["layers"][0]["y"], [34, 42])
    np.testing.assert_allclose(
        panel["layers"][0]["values"], mapped["rmse"], atol=np.ptp(mapped["rmse"]) / 4096
    )


def test_the_figures_refuse_what_they_cannot_draw(tmp_path, mapped):
    with pytest.raises(ValueError, match="score has the shape"):
        mapping_figures(tmp_path, **{**mapped, "score": mapped["score"].T})
    with pytest.raises(ValueError, match="no cell on day 3"):
        mapping_figures(tmp_path, **{**mapped, "maps": np.nan * mapped["maps"]})
    with pytest.raises(ValueError, match="periods must be positive"):
        periods = np.r_[np.inf, mapped["periods"][1:]]
        mapping_figures(tmp_path, **{**mapped, "periods": periods})
