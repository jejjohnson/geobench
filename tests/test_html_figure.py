"""The interactive figures of the reports hold their own data, and give it back."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


REPORTS = Path(__file__).resolve().parent.parent / "reports"


@pytest.fixture(scope="module")
def html_figure():
    spec = importlib.util.spec_from_file_location(
        "html_figure", REPORTS / "html_figure.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def a_map(html_figure):
    values = np.array([[1.0, 2.0, np.nan], [4.0, 5.0, 7.0]])
    ends = np.array([0.0, 2.0])
    layers = [
        {"kind": "field", "values": values, "x": ends, "y": ends[:2], "name": "a"},
        {"kind": "dots", "x": ends, "y": ends, "values": ends, "name": "b"},
    ]
    scale = html_figure.colours("inferno", 1, 7, "°C")
    panel = {"title": "One", "line": "", "scale": scale, "layers": layers}
    return {"kind": "maps", "panels": [panel], "box": [0, 2, 0, 1]}


def test_a_figure_gives_back_the_arrays_it_was_drawn_from(html_figure, tmp_path):
    figure = a_map(html_figure)
    html_figure.write(tmp_path / "one.html", "A < B", "a note", **figure)
    back = html_figure.read(tmp_path / "one.html")
    assert back["title"] == "A < B"
    field, dots = back["panels"][0]["layers"]
    given = figure["panels"][0]["layers"][0]["values"]
    np.testing.assert_allclose(field["values"], given, atol=6 / 8192)
    np.testing.assert_array_equal(dots["x"], [0.0, 2.0])


def test_the_same_figure_is_the_same_file(html_figure, tmp_path):
    for name in ("one.html", "two.html"):
        html_figure.write(tmp_path / name, "t", "n", **a_map(html_figure))
    assert (tmp_path / "one.html").read_bytes() == (tmp_path / "two.html").read_bytes()
