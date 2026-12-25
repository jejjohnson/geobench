"""The figures of tutorial 4.2, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-areas/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/areas.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/areas.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/`); the colours of a map are the Kuroshio's
(`../gp-many-functions/many.js`).
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from fit import APART
from model import HERE, counts, map_of_seas


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
FIGURES = {
    "start": "Days with a buoy in 98 seas",
    "matrix": "What we store and what it means",
    "car": "The ρ of a CAR is not a correlation",
    "mix": "Draws of BYM2",
    "rows": "Hot days come in a row",
    "shrink": "Counted, model and satellite",
    "maps": "The answer on the map",
}
BORROWED = ("unpack", "range", "spaced", "choose", "rgb", "palette", "css", "spot")  # of many.js


def pack(values):
    """Whole numbers from 0 to 255 in base64."""
    whole = np.asarray(values)
    assert whole.min() >= 0
    assert whole.max() < 256
    return base64.b64encode(whole.astype(np.uint8).tobytes()).decode()


def figure_data():
    outlines, part, _ = map_of_seas()
    table = pd.read_csv(HERE / "fits/seas.csv")
    _, _, drawn = counts()
    read = np.zeros((len(part), 366), int)
    read[drawn.sea, drawn.day] = 1 + drawn.hot
    hot = pd.read_csv(HERE / "data/satellite.csv.gz").pivot(index="sea", columns="day", values="hot").to_numpy()
    fits = {
        tag: dict(days=table[f"{tag}_days"].tolist(), hot=table[f"{tag}_hot"].tolist(), **{key: table[f"{tag}_both_{key}"].round(4).tolist() for key in ("mean", "low", "high")})
        for tag in ("all", "tenth")
    }
    return dict(
        seas=outlines["seas"], links=outlines["links"], part=part.tolist(), land=outlines["land"], days=table["all_days"].tolist(), apart=APART,
        days_hot=pack((100 * hot).round()), days_read=pack(read), fits=dict(fits, satellite=table["satellite"].round(4).tolist()),
    )  # fmt: skip


def source():
    """The module without its numbers: the introduction's tools, the Kuroshio's colours, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", text, re.M)[0] for text, names in ((kuroshio, BORROWED), (intro, ("cholesky", "normals"))) for name in names)
    top = "// The figures of 'gp_areas.md': written by geobench's reports/gp-areas/draw.py.\n"
    mine = (HERE / "areas.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False, ensure_ascii=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "areas.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({path.name: path.stat().st_size for path in sorted(folder.iterdir())})
