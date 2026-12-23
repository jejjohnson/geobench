"""Write an interactive figure as one HTML file that holds its own data.

    from html_figure import colours, read, write

    write(path, title, note, kind="maps", panels=[...], **settings)
    spec = read(path)          # the same panels back, with numpy arrays

The file needs no network and no library: the page is `html_figure.html`, and the arrays go
into it as compressed binary. The same inputs give the same bytes, so DVC sees a change
only when the figure changed.

`panels` is a list of dicts, each with a `title`, a `line` below it and a list of `layers`.

A figure of `kind="maps"` moves all its panels together. It takes `box` (west, east, south,
north), `aspect` (a unit north over a unit east, on screen), `columns`, `axes` ("lonlat" draws
degrees), `outline` (rings split by NaN rows, `(N, 2)`), `cut` (True clips the fields to the
outline, False paints the outline as land on top) and `albers` (True for the US map of
`gp-precision-toys`, to read degrees off it). A map panel has a `scale` from `colours`.

| Layer | Its entries |
|---|---|
| `field` | `values (H, W)`, `x` and `y` (first and last centre), `name`; `cells=True` draws the cells unsmoothed |
| `dots` | `x`, `y`, `values`, `size` (radius in pixels at the first view), `name`, `labels`; `edge=True` draws a rim |
| `rings` | `x`, `y`, `name`: hollow circles that mark places |

A figure of `kind="series"` takes `dates` (True when x is in days since 1970) and `linked`
(True zooms its panels together). A series panel has `unit`, and may have `start` (the first
view), `limits` (a fixed y axis), `ticks` (value, text) and `window` (the panel it steers).

| Layer | Its entries |
|---|---|
| `band` | `x`, `low`, `high`, `name` |
| `line` | `x`, `y`, `name`, `style`: "main", "rival" (dashed) or "raw" (thin and grey) |
| `points` | `x`, `y`, `name`, `style`: "seen" or "hidden"; `ticks=True` draws upright marks |
"""

import base64
import gzip
import json
from pathlib import Path

import numpy as np


PAGE = Path(__file__).with_name("html_figure.html")
MISSING = 65535  # stands for NaN among the 16-bit integers


def colours(name, low, high, unit, extend="both"):
    """A colour scale: 64 steps of a matplotlib map between two values."""
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    steps = [to_hex(c) for c in colormaps[name](np.linspace(0, 1, 64))]
    return {"steps": steps, "low": float(low), "high": float(high), "unit": unit, "extend": extend}


def rmse(miss):
    return float(np.sqrt(np.mean(np.square(miss))))


def _whole(array, steps):
    """An array as integers from 0 to `steps`, with the numbers that undo it."""
    low, high = float(np.nanmin(array)), float(np.nanmax(array))
    known = array[~np.isnan(array)]
    if high - low < MISSING and np.array_equal(known, np.round(known)):
        step = 1.0  # days, counts and yes or no stay exact
    else:
        step = (high - low) / steps
    whole = np.round((np.nan_to_num(array, nan=low) - low) / step)
    return np.where(np.isnan(array), MISSING, whole).astype("<u2"), low, step


def _pack(node, blob, kept, place=False):
    """Replace every array by a pointer into `blob`.

    An array is stored as 16-bit differences between neighbours, low bytes first and then high
    bytes, because those compress well. A value is kept to 1 part in 4,096 of its range, a
    sixteenth of a colour step, and a position to 1 part in 65,534.
    """
    if isinstance(node, dict):
        return {k: _pack(v, blob, kept, place=k in ("x", "outline") or (k == "y" and "values" in node)) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [_pack(v, blob, kept) for v in node]
    if isinstance(node, np.generic):
        return node.item()
    if not isinstance(node, np.ndarray):
        return node
    if node.size < 3:
        return node.tolist()
    key = (node.shape, place, node.tobytes())
    if key not in kept:  # panels often share an array
        columns = node.T if node.shape[-1] == 2 else node  # both coordinates of an outline apart
        whole, low, step = _whole(columns, MISSING - 1 if place else 4096)
        change = np.diff(whole.ravel(), prepend=np.uint16(0)).astype("<u2")
        kept[key] = {"$array": len(blob), "shape": list(node.shape), "low": low, "step": step}
        blob += change.view(np.uint8).reshape(-1, 2).T.tobytes()
    return kept[key]


def _thin(outline, box):
    """An outline without the points that lie within 1/5,000 of the box from the last one kept."""
    least, kept, last = (box[1] - box[0]) / 5000, [], None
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


def write(path, title, note, kind, panels, **settings):
    """Write one figure. Settings and layers are described at the top of this file."""
    if "outline" in settings:
        settings["outline"] = _thin(settings["outline"], settings["box"])
    blob = bytearray()
    spec = _pack({"title": title, "note": note, "kind": kind, "panels": panels, **settings}, blob, {})
    head = json.dumps(spec, ensure_ascii=False, allow_nan=False).encode()
    packed = gzip.compress(len(head).to_bytes(4, "little") + head + bytes(blob), 9, mtime=0)
    escaped = title.replace("&", "&amp;").replace("<", "&lt;")
    page = PAGE.read_text(encoding="utf-8").replace("{{title}}", escaped)
    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    path.write_text(page.replace("{{data}}", base64.b64encode(packed).decode()), encoding="utf-8")
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB", flush=True)


def read(path):
    """The figure in a file as `write` was given it, with its arrays."""
    text = Path(path).read_text(encoding="utf-8")
    start = text.index('id="data">') + len('id="data">')
    raw = gzip.decompress(base64.b64decode(text[start : text.index("</script>", start)]))
    size = int.from_bytes(raw[:4], "little")
    blob = memoryview(raw)[4 + size :]

    def unpack(node):
        if isinstance(node, list):
            return [unpack(v) for v in node]
        if not isinstance(node, dict):
            return node
        if "$array" not in node:
            return {k: unpack(v) for k, v in node.items()}
        count, start = int(np.prod(node["shape"])), node["$array"]
        change = np.frombuffer(blob[start : start + 2 * count], np.uint8).reshape(2, count).T
        whole = np.cumsum(change.copy().view("<u2").ravel(), dtype=np.uint16)
        values = np.where(whole == MISSING, np.nan, node["low"] + node["step"] * whole)
        return values.reshape(node["shape"][::-1]).T if node["shape"][-1] == 2 else values.reshape(node["shape"])

    return unpack(json.loads(raw[4 : 4 + size]))
