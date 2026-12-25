"""The figures of the page on stopping early, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-stopping-early/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/stopping.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/stopping.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/`), and three more come from the Kuroshio's (`../gp-many-functions/many.js`).
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from hide import summary
from model import EARTH, HERE, STORM, readings, settings
from storm import on_globe, route


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = ("unpack", "range", "spaced", "choose", "css")  # of many.js
FIGURES = {
    "data": "One day of nine satellites",
    "one": "One pass, sixteen readings",
    "maps": "The map after some steps",
    "split": "What the bar says and what is true",
    "route": "The way of the ship",
    "clock": "The map after some seconds",
    "trust": "One satellite hidden at a time",
}
NAMES = ("SARAL", "CryoSat-2", "CFOSAT", "HY-2B", "HY-2C", "Jason-3", "Sentinel-3A", "Sentinel-3B", "Sentinel-6")
PASS, LONGEST, EACH = 8 / 60, 2800, 30  # hours around the highest reading, km, and every so many readings of the pass


def pack(values, scale, kind):
    whole = np.round(np.asarray(values, float) * scale)
    limits = np.iinfo(kind)
    assert whole.min() >= limits.min and whole.max() <= limits.max
    return base64.b64encode(whole.astype(kind).tobytes()).decode()


def one_pass(rows, satellite):
    """The pass with the highest waves: distance along it in km and the height in m, every 30th reading."""
    top = rows[:, 3].argmax()
    mine = rows[(satellite == satellite[top]) & (np.abs(rows[:, 0] - rows[top, 0]) < PASS)]
    mine = mine[np.argsort(mine[:, 0])]
    places = on_globe(mine[:, 1], mine[:, 2])
    along = np.append(0, np.cumsum(np.linalg.norm(np.diff(places, axis=0), axis=1))) * EARTH
    return [[round(km), round(float(height), 2)] for km, height in zip(along, mine[:, 3], strict=True)][::EACH]


def figure_data():
    rows, satellite = readings(STORM)
    storm = json.loads((HERE / "fits/storm.json").read_text())
    theta, typical = settings(), storm["mean_height"]
    with np.load(HERE / "fits/storm.npz") as saved:
        maps = dict(saved)
    sea, G = maps["sea"], storm["places"]
    lat, lon, _ = route()

    def field(values, scale, fallback=0.0):
        """Fields over the sea as bytes, with something harmless on land."""
        whole = np.full((*values.shape[:-1], len(sea)), fallback)
        whole[..., sea] = values
        return pack(np.clip(whole, 0, 255 / scale), scale, np.uint8)

    ways = {}
    for name, way in storm["ways"].items():
        mean, sd = typical * (1 + maps[f"{name}_mean"]), typical * maps[f"{name}_sd"]
        ways[name] = dict(
            js=way["shown"], mean=field(mean[:, :G], 15), total=field(sd[:, :G], 100),
            rmean=pack(mean[:, G:], 1000, np.int16), rtot=pack(sd[:, G:], 1000, np.int16),
            off=way["off"], work=way["work"], inside=[round(v, 3) for v in way["inside"]], residual=way["residual"], seconds=way["seconds"],
        ) | {"total_": way["total"]}  # fmt: skip
    table = pd.read_csv(HERE / "fits/hidden.csv")
    each = {s: summary(part) for s, part in table.groupby("satellite")}
    trust = [dict(name=NAMES[s]) | {way: {k: round(float(part.loc[way, k]), 4) for k in ("inside", "error")} for way in ("steps, usual bar", "steps, total bar", "every 2")} for s, part in each.items()]
    exact, sure = typical * (1 + maps["mean"]), typical * maps["sd"]
    order = np.stack([(rows[:, 2] + 40) * 1000, (rows[:, 1] - 40) * 1000, -rows[:, 0] * 1000, rows[:, 3] * 1000], axis=1)
    return dict(
        theta=dict(size=round(typical * theta["size"], 4), reach=round(theta["reach"], 2), noise=round(typical * theta["noise"], 4)),
        obs=pack(order, 1, np.uint16), land=pack(~sea, 1, np.uint8), exact=field(exact[:G], 15), data_sd=field(sure[:G], 100), floor=storm["data_sd"],
        rex=exact[G:].round(3).tolist(), rdat=sure[G:].round(3).tolist(), route=np.stack([lat, lon], axis=1).round(2).tolist(),
        pol=ways, **{"pass": [p for p in one_pass(rows, satellite) if p[0] < LONGEST]}, finish=storm["seconds"]["finish"],
        fewer=[{k: round(v, 4) for k, v in one.items()} for one in storm["fewer"]], trust=trust,
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of two other reports, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", kuroshio, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_stopping.md': written by geobench's reports/gp-stopping-early/draw.py.\n"
    mine = (HERE / "stopping.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "stopping.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({path.name: path.stat().st_size for path in sorted(folder.iterdir())})
