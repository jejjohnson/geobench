"""The figures of the page on low rank plus neighbours. Nothing is fitted here: they use the saved results.

    pixi run dvc repro reports/gp-dust-gaps/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/fullscale.mjs`, the module with every figure that pyrox's
page loads (`docs/gp/figures/fullscale.mjs`). The small tools that draw a slider, a plot or a legend, and the styles,
are the introduction's (`../gp-four-forms/`).
"""

import base64
import json
import re

import numpy as np
from model import HERE


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = ("range", "spaced", "choose")  # of many.js
FIGURES = {
    "data": "The dust cloud of 22 June 2020, and the strip between two passes",
    "cut": "One line through the cloud: neighbours, inducing places, or both",
    "remainder": "What the inducing places leave of the kernel",
    "whom": "Which readings does a place listen to?",
    "maps": "Four maps from the same readings",
    "split": "How to split the work",
    "hidden": "The error in hidden strips",
    "clock": "Seconds for one score, and to choose the neighbours",
}


def packed(values, low, high, land):
    """A byte a cell: 0 to 254 from `low` to `high`, 255 land."""
    byte = np.clip(np.rint((values - low) / (high - low) * 254), 0, 254).astype(np.uint8)
    byte[land] = 255
    return base64.b64encode(byte.tobytes()).decode()


def figure_data():
    with np.load(HERE / "data/dust.npz") as file:
        depth, lon, lat, land = file["depth"][list(file["days"]).index(22)].astype(float), file["lon"], file["lat"], file["land"]
    # a byte a cell: 0 not seen, 1 to 254 from -2.4 to 1.8 in log(0.3 + depth), 255 land
    seen, z = np.isfinite(depth), np.log(0.3 + np.nan_to_num(depth))
    day = np.where(seen, np.clip(np.rint((z + 2.4) / 4.2 * 253) + 1, 1, 254), 0).astype(np.uint8)
    day[land & ~seen] = 255
    patch, hidden, times = (json.loads((HERE / "fits" / f"{name}.json").read_text()) for name in ("patch", "hidden", "times"))
    with np.load(HERE / "fits/patch.npz") as file:
        maps = {name: packed(file[name], -2.1, 2.1, file["land"]) for name in ("exact", "near", "low", "both")}
        maps |= {name + "sd": packed(file[name + "_bar"], 0, 0.7, file["land"]) for name in ("exact", "near", "low", "both")}
    columns = ("inducing", "neighbours", "kl", "close", "gaps")
    return dict(
        day=base64.b64encode(day.tobytes()).decode(), west=round(float(lon[0]), 3), south=round(float(lat[0]), 3), mean=round(patch["mean"], 4), **maps,
        miss={name: round(patch[name]["largest_miss"], 3) for name in ("near", "both")},
        split=sorted([float(f"{row[name]:.4g}") for name in columns] for row in patch["rows"]),
        hidden={name: hidden[name] for name in ("edges", "readings", "strips", "by")} | {"ways": {way: {name: [float(f"{v:.3g}") for v in row[name]] for name in ("by_distance", "by_strip")} for way, row in hidden["ways"].items()}},
        times={"cores": times["cores"], "rows": [row | {name: float(f"{row[name]:.3g}") for name in ("choose", "score")} for row in times["rows"]]},
    )  # fmt: skip


def source():
    """The module without its numbers: the introduction's tools, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", kuroshio, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_fullscale.md': written by geobench's reports/gp-dust-gaps/draw.py.\n"
    mine = (HERE / "dust.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "fullscale.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({path.name: path.stat().st_size for path in sorted(folder.iterdir())})
