"""Interactive figures, each one HTML file that holds its own data.

A figure needs no network and no library: the page is `interactive.html`, and the arrays
go into it as compressed integers. The same inputs give the same bytes, so DVC sees a
change only when the figure changed.

A figure is a list of panels: dicts with a `title`, a `line` below it and `layers`.

**Maps** (`kind="maps"`) move all their panels together. The figure takes `box` (west,
east, south, north), `aspect` (a unit north over a unit east, on screen), `columns`,
`axes` ("lonlat" draws degrees; "log" draws logarithmic axes with their two `names`, and
then every position is a log₁₀), `outline` (rings split by NaN rows, `(N, 2)`), `cut`
(True clips the fields to the outline, False paints the outline as land on top) and
`albers` (True for the United States map of `reports/gp-precision-toys`, to read degrees
off it). A panel has a `scale` from `colour_scale`. Its layers, by `kind`:

- `field`: `values (H, W)`, `x` and `y` (the first and last centre), `name`;
  `cells=True` draws the cells unsmoothed. Cells of unequal width have all their centres
  in `x (W,)` and `y (H,)`, increasing, and are never smoothed. `exact=True` keeps the
  values as `float32`, for a field with a few values so far from the others that the
  steps of `write_figure` are too few.
- `dots`: `x`, `y`, `values`, `size` (radius in pixels at the first view), `name`,
  `labels`; `edge=True` draws a rim. A dot whose value is NaN is left out.
- `rings`: `x`, `y`, `name`, `labels`: hollow circles that mark places.
- `lines`: `x`, `y`, `name`: lines split by NaN, such as a contour; `dashed=True`.

**Series** (`kind="series"`) take `dates` (True when x is in days since 1970), `linked`
(True zooms the panels together) and `columns`. A panel has a `unit`, and may have
`start` (the first view), `limits` (a fixed y axis), `ticks` (pairs of a value and its
text) and `window` (the index of the panel it steers). Its layers, by `kind`:

- `band`: `x`, `low`, `high`, `name`.
- `line`: `x`, `y`, `name`, `style`: "main", "rival" (dashed) or "raw" (thin and grey).
- `points`: `x`, `y`, `name`, `style`: "seen" or "hidden"; `ticks=True` draws upright
  marks.
"""

from __future__ import annotations

import base64
import gzip
import html
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from jaxtyping import Float


PAGE = Path(__file__).with_name("interactive.html")
# Stands for NaN among the 16-bit integers.
MISSING = 65535
VALUE_STEPS = 4096
PLACE_STEPS = MISSING - 1


def colour_scale(
    name: str,
    low: float,
    high: float,
    unit: str,
    extend: Literal["both", "min", "max", "neither"] = "both",
) -> dict[str, Any]:
    """The colours between two values: 64 steps of a matplotlib colour map.

    Args:
        name: The matplotlib colour map.
        low: The value of its first colour.
        high: The value of its last colour.
        unit: What stands under the colour bar.
        extend: At which ends values may lie beyond the scale.

    Examples:
        >>> scale = colour_scale("gray", 0, 1, "°C", "neither")
        >>> scale["steps"][0], scale["steps"][-1], len(scale["steps"])
        ('#000000', '#ffffff', 64)
    """
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    steps = [to_hex(colour) for colour in colormaps[name](np.linspace(0, 1, 64))]
    ends = {"low": float(low), "high": float(high)}
    return {"steps": steps, **ends, "unit": unit, "extend": extend}


def write_figure(
    path: str | Path,
    title: str,
    note: str,
    kind: Literal["maps", "series"],
    panels: list[dict[str, Any]],
    **settings: Any,
) -> None:
    """Write one figure as an HTML file. The module's docstring lists what it can hold.

    A value is kept to 1 part in 4,096 of its array's range, a position to 1 in 65,534,
    and whole numbers exactly. The values of a layer with `exact=True` are kept
    as `float32`. An outline loses the points too close together to see.

    Args:
        path: Where the file goes; its folder is made if it is missing.
        title: The heading.
        note: A sentence or two under the figure.
        kind: Whether the panels are maps or series.
        panels: The panels, in reading order.
        settings: The figure's other entries, such as `box` or `dates`.
    """
    if "outline" in settings:
        settings["outline"] = _thin(settings["outline"], settings["box"])
    figure = {"title": title, "note": note, "kind": kind, "panels": panels, **settings}
    blob = bytearray()
    spec = _pack(figure, blob, {})
    head = json.dumps(spec, ensure_ascii=False, allow_nan=False).encode()
    raw = len(head).to_bytes(4, "little") + head + bytes(blob)
    data = base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode()

    page = PAGE.read_text(encoding="utf-8")
    page = page.replace("{{title}}", html.escape(title, quote=False))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page.replace("{{data}}", data), encoding="utf-8")


def read_figure(path: str | Path) -> dict[str, Any]:
    """The figure in a file, as `write_figure` was given it, with NumPy arrays."""
    text = Path(path).read_text(encoding="utf-8")
    opening = 'id="data">'
    start = text.index(opening) + len(opening)
    data = text[start : text.index("</script>", start)]
    raw = gzip.decompress(base64.b64decode(data))
    size = int.from_bytes(raw[:4], "little")
    return _unpack(json.loads(raw[4 : 4 + size]), raw[4 + size :])


def _thin(
    outline: Float[np.ndarray, "point 2"], box: list[float]
) -> Float[np.ndarray, "kept 2"]:
    """An outline without the points within 1/5,000 of the box of the last one kept."""
    least = (box[1] - box[0]) / 5000
    kept, last = [], None
    for k, point in enumerate(outline):
        ends = k + 1 == len(outline) or np.isnan(outline[k + 1, 0])
        if np.isnan(point[0]):
            last = None
        elif last is not None and not ends and np.abs(point - last).max() < least:
            continue
        else:
            last = point
        kept.append(point)
    return np.array(kept)


def _integers(array: np.ndarray, steps: int) -> tuple[np.ndarray, float, float]:
    """q = round((x − low) / step), with low and step; NaN becomes `MISSING`."""
    known = array[~np.isnan(array)]
    low = float(known.min()) if known.size else 0.0
    span = float(known.max()) - low if known.size else 0.0
    whole = span < MISSING and np.array_equal(known, np.round(known))
    # Days, counts, and yes or no stay exact.
    step = 1.0 if whole or span == 0 else span / steps
    q = np.round((np.nan_to_num(array, nan=low) - low) / step)
    return np.where(np.isnan(array), MISSING, q).astype("<u2"), low, step


def _pack(
    node: Any, blob: bytearray, kept: dict, place: bool = False, exact: bool = False
) -> Any:
    """Replace every array of a figure by a pointer into `blob`.

    An array is stored as the differences between neighbours, low bytes first and then
    high bytes, because those compress well. Panels often share one: it is stored once.
    """
    if isinstance(node, dict):
        # Positions are read more closely than values, since a map can be zoomed.
        placed = "values" in node or node.get("kind") == "lines"
        places = {"x", "outline"} | ({"y"} if placed else set())
        kept_as_is = {"values"} if node.get("exact") else set()
        return {
            k: _pack(v, blob, kept, k in places, k in kept_as_is)
            for k, v in node.items()
        }
    if isinstance(node, list | tuple):
        return [_pack(v, blob, kept) for v in node]
    if isinstance(node, np.generic):
        return node.item()
    if not isinstance(node, np.ndarray):
        return node
    if exact:
        pointer = {"$array": len(blob), "shape": list(node.shape), "exact": True}
        blob += node.astype("<f4").tobytes()
        return pointer
    if node.size < 3 and not np.isnan(node).any():
        return node.tolist()
    key = (node.shape, place, node.tobytes())
    if key not in kept:
        # The two coordinates of an outline go one after the other.
        columns = node.T if node.shape[-1] == 2 else node
        whole, low, step = _integers(columns, PLACE_STEPS if place else VALUE_STEPS)
        change = np.diff(whole.ravel(), prepend=np.uint16(0)).astype("<u2")
        pointer = {"$array": len(blob), "shape": list(node.shape)}
        kept[key] = {**pointer, "low": low, "step": step}
        blob += change.view(np.uint8).reshape(-1, 2).T.tobytes()
    return kept[key]


def _unpack(node: Any, blob: bytes) -> Any:
    """Undo `_pack`."""
    if isinstance(node, list):
        return [_unpack(v, blob) for v in node]
    if not isinstance(node, dict):
        return node
    if "$array" not in node:
        return {k: _unpack(v, blob) for k, v in node.items()}
    shape, start = node["shape"], node["$array"]
    count = int(np.prod(shape))
    if node.get("exact"):
        return np.frombuffer(blob, "<f4", count, start).reshape(shape).copy()
    planes = np.frombuffer(blob, np.uint8, 2 * count, start).reshape(2, count)
    change = planes.T.copy().view("<u2").ravel()
    whole = np.cumsum(change, dtype=np.uint16)
    values = np.where(whole == MISSING, np.nan, node["low"] + node["step"] * whole)
    if shape[-1] == 2:
        return values.reshape(shape[::-1]).T
    return values.reshape(shape)
