"""An interactive figure gives back the data it holds; a compact PNG keeps its look."""

from __future__ import annotations

import io

import numpy as np
import pytest

from geobench.figures.compact import save_compact_png
from geobench.figures.interactive import colour_scale, read_figure, write_figure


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
