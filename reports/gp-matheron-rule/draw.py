"""Every figure of tutorial 7.2, as `html/<name>.html`, one figure a file, and `html/matheron.mjs`, the module
with every figure that pyrox's page loads (`docs/gp/figures/matheron.mjs`). The small tools that draw a plot or a
key, and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`), and a few
more come from `../gp-many-functions/many.js`.
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from model import HERE, floor, steps


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = ("range", "spaced", "choose", "css")  # of many.js
FIGURES = {
    "data": "The Samoan Passage, and what six ships see of it",
    "best": "The best guess and possible sea floors on one line",
    "rule": "Matheron's rule, step by step",
    "pairs": "Slide the draws, don't select them",
    "torus": "A draw on the torus",
    "maps": "The rule on the whole map",
    "histogram": "The sills of 1,000 possible sea floors",
    "where": "Where the sill is",
    "trust": "The sill in 57 other pieces of the ocean",
}


def whole(values):
    """Whole numbers in two bytes each."""
    return base64.b64encode(np.rint(values).astype("<i2").tobytes()).decode()


def figure_data():
    ocean, fit = floor(), json.loads((HERE / "fits/passage.json").read_text())
    boxes = pd.read_csv(HERE / "fits/boxes.csv")
    with np.load(HERE / "fits/passage.npz") as file:
        sills, alone, places = file["sills"], file["alone"], file["places"]
    names = ["west", "south", "truth", "3/2_best", "3/2_low", "3/2_middle", "3/2_high", "alone_low", "alone_middle", "alone_high"]
    spots = np.argwhere(places)
    return dict(
        depth=whole(ocean["depth"][0]), step=[round(d, 4) for d in steps(ocean["south"][0])[::-1]],
        best=fit["settings"]["3/2"], sills=np.rint(np.sort(sills)).astype(int).tolist(), alone=np.rint(np.sort(alone)).astype(int).tolist(),
        guess=round(fit["best"]["depth"]), truth=round(fit["truth"]["depth"]),
        places=[[int(r), int(c), int(places[r, c])] for r, c in spots],
        boxes=boxes[names].round(1).sort_values("truth").to_numpy().tolist(),
    )  # fmt: skip


def source():
    """The module without its numbers: the borrowed tools, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    many = (KUROSHIO / "many.js").read_text(encoding="utf-8")
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", many, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_matheron.md': written by geobench's reports/gp-matheron-rule/draw.py.\n"
    mine = (HERE / "matheron.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":")))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "matheron.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
