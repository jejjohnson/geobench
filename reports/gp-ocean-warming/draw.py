"""The figures of the page on the mean, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-ocean-warming/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/mean.mjs`, the module with every figure that pyrox's page loads
(`docs/gp/figures/mean.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`,
`../gp-two-coasts/graph.js`, `../gp-ozone-hole/ozone.js` and `../gp-red-tide/zoo.js`. The figure in which the reader
turns the depth and the size of the misfit computes its Gaussian process in the browser.
"""

import base64
import json
import re
from pathlib import Path

import numpy as np
from model import DEEP_LIGHT, FADES, LONGER, SUMMER, record, summers


HERE = Path(__file__).parent
INTRO, KUROSHIO, COASTS, OZONE, TIDE = (HERE.parent / name for name in ("gp-four-forms", "gp-many-functions", "gp-two-coasts", "gp-ozone-hole", "gp-red-tide"))
BORROWED = {KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"), COASTS / "graph.js": ("mix", "onTheme", "scale"), OZONE / "ozone.js": ("halves",), TIDE / "zoo.js": ("quiet",)}
LEVELS = np.arange(1, 82, 2.0)  # m, the rows of the picture of the water
COLD, WARM = 4.0, 17.0  # °C, the ends of its colours
FIGURES = {
    "data": "One summer at Ocean Station Papa",
    "trend": "The temperature against the heat, with two straight lines",
    "settings": "How often the error bar of the trend holds",
    "outside": "September, from five means",
    "misfit": "The depth against the misfit",
    "judge": "Eleven summers and the thermometers on the wire",
    "changes": "The depth from slow and from fast changes",
    "pieces": "One summer taken apart",
}


def load(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def listed(values, digits):
    return [None if not np.isfinite(v) else round(float(v), digits) for v in values]


def picture(depth, water):
    """The water between 1 and 81 m on every day, as one byte a point; 255 is a day without a thermometer."""
    out = np.full((len(water), len(LEVELS)), 255.0)
    for row, p in zip(out, water, strict=True):
        ok = np.isfinite(p)
        if ok.sum() > 7:
            row[:] = np.round((np.interp(LEVELS, depth[ok], p[ok]) - COLD) / (WARM - COLD) * 254)
    assert out.min() >= 0 and out.max() <= 255, "a temperature doesn't fit"
    return base64.b64encode(out.astype(np.uint8).tobytes()).decode()


def figure_data():
    d, said, hidden = summers(record(), LONGER), load("summers"), load("hidden")
    rows = []
    for s, row in enumerate(said["years"]):
        rows.append(dict(
            year=row["year"], y=listed(d["y"][s], 2), heat=listed(d["heat"][s], 2), light=listed(d["light"][s], 2), wind=listed(d["wind"][s], 3), net=listed(d["net"][s], 0), speed=listed(d["wind_speed"][s], 1),
            layer=listed(d["layer"][s], 1), water=picture(d["depth"], d["water"][s]), judge={k: round(row["judge"][k], 3) for k in ("low", "middle", "high", "mean_rate", "spread")},
            trend={k: [float(f"{v:.5g}") for v in np.ravel(said["trend"][s][k])] for k in ("beta", "cov", "plain_beta", "plain_cov")}, flat={k: listed(said["trend"][s][k], 1) for k in ("gls", "plain", "orthogonal")},
            depths={k: listed(v["depths"][s], 3) for k, v in said["models"].items() if v["depths"]}, piece={k: v if k == "misfit" else round(v, 4) for k, v in said["pieces"][s].items() if k != "last"},
            september={k: {w: listed(v[s][w], 2) for w in ("mean", "sd")} for k, v in hidden["curves"].items()},
        ))  # fmt: skip
    drift = [{k: listed(v, 4) if k == "theta" else round(v, 2) for k, v in r.items() if k in ("size", "theta", "evidence")} for r in said["drift"] if not r["wind"]]
    return dict(summers=rows, days=SUMMER, light=[DEEP_LIGHT, FADES], levels=len(LEVELS), colours=[COLD, WARM], drift=drift, changes=[dict(days=r["days"], depth=round(r["depth"], 1), each=listed(r["each"], 1)) for r in said["changes"]], settings=load("settings")["rows"])


def source():
    """The module without its numbers: the tools of five other reports, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", file.read_text(encoding="utf-8"), re.M)[0] for file, names in BORROWED.items() for name in names)
    top = "// The figures of 'gp_mean.md': written by geobench's reports/gp-ocean-warming/draw.py.\n"
    mine = (HERE / "mean.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", palette, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "mean.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
