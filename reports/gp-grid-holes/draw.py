"""The figures of the page on a grid with holes. Nothing is fitted here: they use the saved settings.

    pixi run dvc repro reports/gp-grid-holes/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/holes.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/holes.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/`).
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from model import FEWEST, HERE


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = ("range", "spaced", "choose")  # of many.js
FIGURES = {
    "data": "The Bay of Biscay under the clouds, spring 2021",
    "product": "One product through the mask, step by step",
    "stops": "When the full grid stops paying",
    "steps": "Conjugate gradients on one line through the bay",
    "draws": "The best guess and possible springs",
    "cloud": "The error under borrowed clouds",
    "clock": "Seconds for the weights, with more and more clouds",
}


def figure_data():
    with np.load(HERE / "data" / "bay.npz") as file:
        maps, lat, lon = file["log_chl"], file["lat"], file["lon"]
    # a byte a cell: 0 not seen, 1 to 254 from -1.5 to 1.5 in log10, 255 land
    seen = np.isfinite(maps)
    byte = np.where(seen, np.clip(np.rint((np.nan_to_num(maps) + 1.5) / 3 * 253) + 1, 1, 254), 0).astype(np.uint8)
    byte[:, seen.sum(0) < FEWEST] = 255
    hidden = json.loads((HERE / "fits" / "hidden.json").read_text())
    rows = pd.read_csv(HERE / "fits" / "times.csv")
    times = {way: one.seconds.tolist() for way, one in rows.groupby("way")}
    days, places = int(rows.days[0]), int(rows.places[0])
    return dict(
        chl=base64.b64encode(byte.tobytes()).decode(), south=round(float(lat[0]), 4), west=round(float(lon[0]), 4),
        settings={n: float(f"{v:.4g}") for n, v in json.loads((HERE / "fits" / "settings.json").read_text())["settings"].items()},
        hidden={name: hidden[name] for name in ("cells", "by_age", "by_round")},
        times=times | {"share": sorted(rows.share.unique().tolist()), "days": days, "places": places, "even": 1 - (1 / days + 1 / places) ** 0.5},
    )  # fmt: skip


def source():
    """The module without its numbers: the introduction's tools, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", kuroshio, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_holes.md': written by geobench's reports/gp-grid-holes/draw.py.\n"
    mine = (HERE / "holes.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "holes.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({path.name: path.stat().st_size for path in sorted(folder.iterdir())})
