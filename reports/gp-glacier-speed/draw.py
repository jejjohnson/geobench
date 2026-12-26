"""The figures of the page on SVGP as linear algebra, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-glacier-speed/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/whitened.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/whitened.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`
and `../gp-two-coasts/graph.js`.
"""

import base64
import json
import re

import numpy as np
from model import HERE, SPAN, YEAR, load, noise, saved_settings


INTRO = HERE.parent / "gp-four-forms"
BORROWED = {
    INTRO / "start.js": ("cholesky", "forward"),
    HERE.parent / "gp-many-functions/many.js": (
        "unpack",
        "range",
        "spaced",
        "choose",
        "rgb",
    ),
    HERE.parent / "gp-two-coasts/graph.js": ("mix", "onTheme", "scale"),
}
FIGURES = {
    "data": "Twelve years of a glacier",
    "columns": "A covariance, and what a weight does",
    "strip": "One place, a few weights",
    "uneven": "How uneven the matrices are",
    "climb": "Many small steps, or one solve",
    "solves": "The bound, counted",
    "result": "The speed of the glacier, 2013 to 2025",
    "hidden": "Weeks that nobody saw",
}
SPOTS = (0, 4, 10, 20, 40)  # km inland, the places that a figure can show alone
STRIP = (
    4.0,
    (2019.0, 2022.0),
    400,
)  # km inland, years, and the most readings: the GP that runs in the browser
BIN = 10  # days
CROP = (-196_000, -112_000, -2_300_000, -2_252_000)  # m, the piece of the map


def pack(values, kind):
    return base64.b64encode(np.asarray(values, kind).tobytes()).decode()


def usual_map(line):
    """The mean speed around the glacier on a logarithmic scale, and the centre line in its pixels."""
    with np.load(HERE / "data/mean_speed.npz") as saved:
        x, y, speed = saved["x"], saved["y"], saved["speed"]
    across, down = (x >= CROP[0]) & (x <= CROP[1]), (y >= CROP[2]) & (y <= CROP[3])
    x, y, speed = x[across], y[down], speed[np.ix_(down, across)]
    shade = (
        np.clip((np.log10(np.maximum(speed, 1)) - np.log10(50)) / np.log10(200), 0, 1)
        * 255
    )
    to_pixel = lambda p: np.stack(
        [
            (p[:, 0] - x[0]) / (x[1] - x[0]) + 0.5,
            (p[:, 1] - y[0]) / (y[1] - y[0]) + 0.5,
        ],
        1,
    )
    out = dict(
        w=len(x),
        h=len(y),
        km=round(float(x[1] - x[0]) / 1000, 3),
        map=pack(np.rint(shade), np.uint8),
        line=to_pixel(line[::4]).round(1).ravel().tolist(),
    )
    return out, to_pixel


def figure_data():
    data, usual = load()
    with np.load(HERE / "data/speed.npz") as saved:
        line, inland = saved["line"], saved["inland"]
    mean, to_pixel = usual_map(line)
    places = []
    for x in SPOTS:
        p = int(np.flatnonzero(inland == x)[0])
        rows = data.place == p
        places.append(
            dict(
                x=x,
                usual=round(float(usual[p])),
                at=to_pixel(line[[p]])[0].round(1).tolist(),
                t=pack(np.rint((data.t[rows] - SPAN[0]) * YEAR), np.int16),
                y=pack(np.rint(data.y[rows] * 10), np.int16),
            )
        )
    # all readings, in bins of ten days: the front is the first row
    column, row = (
        ((data.t - SPAN[0]) * YEAR / BIN).astype(int),
        np.rint(data.x * 2).astype(int),
    )
    wide = int((SPAN[1] - SPAN[0]) * YEAR / BIN) + 1
    total, hits = (
        np.bincount(row * wide + column, weight, 97 * wide) for weight in (data.y, None)
    )
    seen = np.where(
        hits > 0, np.clip(np.rint(3 * total / np.maximum(hits, 1)), -127, 127), -128
    )
    settings = saved_settings()
    x, span, most = STRIP
    part = data.take(
        np.flatnonzero((data.x == x) & (data.t > span[0]) & (data.t < span[1]))
    )
    part = part.take(
        np.sort(
            np.random.default_rng(0).choice(
                len(part.y), min(most, len(part.y)), replace=False
            )
        )
    )
    strip = dict(
        span=span,
        t=part.t.round(4).tolist(),
        y=part.y.round(2).tolist(),
        d=noise(settings, part._replace(group=np.ones(len(part.y)))).round(3).tolist(),
        size=round(float(settings[0] * np.exp(-x / settings[1])), 3),
        memory=round(float(settings[3]), 3),
    )
    said, hid = (
        json.loads((HERE / f"fits/{name}.json").read_text())
        for name in ("explain", "hidden")
    )
    keep = lambda values: [float(f"{v:.4g}") for v in values]
    with np.load(HERE / "fits/map.npz") as saved:
        field = dict(
            mean=pack(np.clip(np.rint(3 * saved["mean"]), -127, 127), np.int8),
            sd=pack(np.clip(np.rint(20 * saved["sd"]), 0, 255), np.uint8),
        )
    return dict(
        N=len(data.y), span=SPAN, mean=mean, places=places, seen=pack(seen, np.int8), strip=strip, map=field,
        uneven=[{name: (row[name] if name in ("M", "single") else float(f"{row[name]:.4g}")) for name in ("M", "K_ZZ", "C", "raw", "B", "single")} for row in said["uneven"]],
        climb=[dict(M=way["M"], steps=way["steps"], raw=keep(way["raw"]), whitened=keep(way["whitened"])) for way in said["climb"]],
        hidden=[dict(start=round(row["span"][0], 4), N=row["N"], **{name: round(row["scores"][name]["rms"], 2) for name in ("season", "line", "few", "fine")}) for row in hid["by_window"]],
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of three other reports, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(
        re.search(
            rf"^(?:const|function) {name}\b.*$", file.read_text(encoding="utf-8"), re.M
        )[0]
        for file, names in BORROWED.items()
        for name in names
    )
    top = "// The figures of 'gp_whitened.md': written by geobench's reports/gp-glacier-speed/draw.py.\n"
    mine = (HERE / "glacier.js").read_text(encoding="utf-8")
    return "\n".join(
        [
            top + "const DATA = JSON.parse(`__DATA__`);",
            palette,
            tools,
            borrowed,
            mine,
            intro[intro.index("export default") :],
        ]
    )


if __name__ == "__main__":
    shell = re.search(
        r'^PAGE = """(.*?)"""$',
        (INTRO / "draw.py").read_text(encoding="utf-8"),
        re.S | re.M,
    )[1]
    module = source().replace(
        "__DATA__", json.dumps(figure_data(), separators=(",", ":"))
    )
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "whitened.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(
            title=title,
            css=style,
            script=module.replace("export default", "const figures ="),
            model=json.dumps([["figure", name], ["alt", title]]),
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
