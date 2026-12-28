"""The figure files of the tutorials: numbers in base64, the module, and its pages."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import numpy as np
import pytest

from geobench.tutorials.figures import (
    borrowed_code,
    figure_module,
    figure_page,
    pack,
    rounded,
    with_data,
    write_figures,
)


START = """// header
const COLOURS = `
  --sea: blue;
`;
// ---- small tools
const slider = (x) => x;
const place = (x) => x;
// ---- the model
const ring = 1;
export default { render };
"""


def unpack(text: str, kind: str) -> list[float]:
    return np.frombuffer(base64.b64decode(text), kind).tolist()


@pytest.fixture
def tools(tmp_path: Path) -> Path:
    file = tmp_path / "start.js"
    file.write_text(START, encoding="utf-8")
    return file


def test_pack_keeps_values_to_half_a_step() -> None:
    values = np.array([[1.234, -5.678], [0.0, 9.87]])
    whole = np.array(unpack(pack(values, "i2", scale=100, zero=1.0), "<i2"))
    np.testing.assert_allclose(whole / 100 + 1.0, values.ravel(), atol=0.005 + 1e-12)


def test_pack_marks_what_is_missing_and_keeps_floats() -> None:
    assert unpack(pack([1.0, np.nan], "i2", missing=-9), "<i2") == [1, -9]
    assert unpack(pack([0.1, np.nan], "f4"), "<f4")[0] == np.float32(0.1)


@pytest.mark.parametrize("values", [[200.0], [-129.0], [np.nan]])
def test_pack_refuses_a_number_that_does_not_fit(values: list[float]) -> None:
    with pytest.raises(ValueError, match="does not fit in int8"):
        pack(values, "i1")


def test_rounded_gives_none_where_json_has_no_number() -> None:
    assert rounded([[1.26, np.inf], [np.nan, -2.0]], 1) == [[1.3, None], [None, -2.0]]


def test_borrowed_code_is_the_line_of_each_name(tmp_path: Path) -> None:
    file = tmp_path / "other.js"
    file.write_text("const ab = 0;\nconst a = 1;\nfunction b(x) { return x; }\n")
    assert borrowed_code(file, ["a", "b"]) == (
        "const a = 1;\nfunction b(x) { return x; }"
    )
    with pytest.raises(KeyError, match="no line for 'c'"):
        borrowed_code(file, ["c"])


def test_figure_module_puts_the_parts_in_order(tools: Path, tmp_path: Path) -> None:
    folder = tmp_path / "gp-a-report"
    folder.mkdir()
    own, other = folder / "own.js", tmp_path / "other.js"
    own.write_text("const drawing = 2;")
    other.write_text("const lent = 3;")
    module = figure_module(tools, "gp_a.md", [own], {other: ["lent"]})
    order = ["'gp_a.md'", "__DATA__", "COLOURS", "slider", "lent", "drawing", "export"]
    assert [module.index(part) for part in order] == sorted(
        module.index(part) for part in order
    )
    assert "reports/gp-a-report/draw.py" in module
    assert "ring" not in module
    assert "place" not in module
    assert "the 'gp_a*' pages" in figure_module(tools, "gp_a*", [own])


def test_with_data_refuses_what_json_does_not_have() -> None:
    assert with_data("d = `__DATA__`", {"a": [1, None]}) == 'd = `{"a":[1,null]}`'
    assert "é" in with_data("__DATA__", "é", ascii_only=False)
    with pytest.raises(ValueError, match="Out of range"):
        with_data("__DATA__", float("nan"))


def test_figure_page_and_write_figures(tmp_path: Path) -> None:
    style = tmp_path / "start.css"
    style.write_text(":host { --ink: black; }")
    module = "export default { render };"
    page = figure_page("A map", module, style, {"figure": "a_map", "alt": "A map"})
    assert "const figures = { render };" in page
    assert ":root { --ink: black; }" in page
    shown = re.search(r"new Map\((.*?)\), el", page)
    assert shown is not None
    assert json.loads(shown[1]) == [["figure", "a_map"], ["alt", "A map"]]

    folder = tmp_path / "html"
    sizes = write_figures(folder, "gp_a", module, {"a_map": "A map"}, style)
    assert (folder / "gp_a.mjs").read_text() == module
    assert (folder / "a_map.html").read_text() == page
    assert sizes == {file.name: file.stat().st_size for file in folder.iterdir()}
