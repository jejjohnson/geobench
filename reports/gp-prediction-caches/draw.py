"""Every figure of tutorial 8.3, as `html/<name>.html`, one figure a file, and `html/caches.mjs`, the module
with every figure that pyrox's page loads (`docs/gp/figures/caches.mjs`). The small tools that draw a plot or a
key, and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`), and a few
more come from `../gp-many-functions/many.js` and `../gp-matheron-rule/matheron.js`.
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from model import FIT_MONTH, HERE


INTRO, KUROSHIO, SAMOA = (
    HERE.parent / "gp-four-forms",
    HERE.parent / "gp-many-functions",
    HERE.parent / "gp-matheron-rule",
)
BORROWED = {
    KUROSHIO / "many.js": ("range", "spaced", "choose"),
    SAMOA / "matheron.js": ("dark", "legend"),
}
FIGURES = {
    "data": "Salinity in the deep Pacific, and what was wrong with it",
    "cost": "What each way costs",
    "steps": "The error bar after some Lanczos steps",
    "probes": "Error bars from random numbers",
    "without": "What a float is compared with",
    "found": "The drifting floats that we find",
}
STEPS = (10, 40, 100, 200, 300, 400, 600, 1000)  # of the ones in `caches.py`
LINE = 30  # the column of the map at 179° W
EXAMPLES = (
    4902402,
    3901291,
    5903825,
    5903805,
    4903286,
    4902368,
)  # four that drift, a good one and a false alarm
WAYS = ("median of twenty", "without the float", "without suspicious floats")


def pack(values, kind="<i2"):
    return base64.b64encode(np.rint(values).astype(kind).tobytes()).decode()


def bits(mask):
    return base64.b64encode(
        np.packbits(mask.ravel(), bitorder="little").tobytes()
    ).decode()


def figure_data():
    counted = json.loads((HERE / "fits/caches.json").read_text())
    with np.load(HERE / "data/sea.npz") as file:
        sea, land = file["coarse"], file["land"]
    with np.load(HERE / "fits/caches.npz") as file:
        fit = dict(file)
    floats = pd.read_csv(HERE / "fits/floats.csv").query("month == @FIT_MONTH")
    left = pd.DataFrame(
        fit["floats"][:, 1:],
        index=fit["floats"][:, 0].astype(int),
        columns=["all", "one", "one_sd", "float", "float_sd"],
    )

    # -99.99: no correction yet, -99.98: the expert threw it away
    drift = (
        floats["drift"]
        .clip(-90, 300)
        .fillna(floats["useless"].map({True: -99.98, False: -99.99}))
    )
    column = np.full(sea.shape, -1)
    column[sea] = np.arange(sea.sum())
    along = column[:, LINE]
    rows = along[along >= 0]
    judged = floats[floats["drift"].notna()]
    scale = [
        judged["drift"],
        *(judged[f"{w} | {k}"] for k in ("miss", "score") for w in WAYS),
    ]
    named = floats.set_index("name").join(left).loc[list(EXAMPLES)].reset_index()
    six = named[
        [
            "name",
            "readings",
            "lat",
            "lon",
            "all",
            "one",
            "one_sd",
            "float",
            "float_sd",
            "without suspicious floats | miss",
            "spread",
            "drift",
        ]
    ]
    return dict(
        land=bits(land), sea=bits(sea), ids=floats["name"].tolist(),
        floats=pack(np.stack([100 * floats["lat"], 100 * floats["lon"], floats["sent"] - 34_000, 100 * drift], axis=1)),
        J=STEPS, sd=pack(500 * fit["bar"], "<u2"), over=pack(500 * fit["over"][[list(map(int, counted["love"])).index(J) for J in STEPS]], "<u2"),
        line=dict(
            lat=(np.arange(-39, 60, 2)[along >= 0]).tolist(), sd=fit["bar"][rows].round(2).tolist(), L=list(map(int, counted["solves"])),
            signs=fit["signs"][:, rows].round().astype(int).tolist(), misses=np.sqrt(fit["misses"][:, rows]).round(2).tolist(),
        ),
        neg=[round(100 * s["signs_negative"]) for s in counted["solves"].values()], off=[round(100 * s["misses_relative"], 1) for s in counted["solves"].values()],
        six=[[int(r[0]), int(r[1]), *np.round(r[2:], 1).tolist()] for r in six.to_numpy()],
        judged=pack(100 * np.stack(scale, axis=1).clip(-300, 300)),
    )  # fmt: skip


def source():
    """The module without its numbers: the borrowed tools, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(
        re.search(
            rf"^(?:const|function) {name}\b.*$", file.read_text(encoding="utf-8"), re.M
        )[0]
        for file, names in BORROWED.items()
        for name in names
    )
    top = "// The figures of 'gp_caches.md': written by geobench's reports/gp-prediction-caches/draw.py.\n"
    mine = (HERE / "caches.js").read_text(encoding="utf-8")
    return "\n".join(
        [
            top + "const DATA = JSON.parse(`__DATA__`);",
            colours,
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
    (folder / "caches.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(
            title=title,
            css=style,
            script=module.replace("export default", "const figures ="),
            model=json.dumps([["figure", name], ["alt", title]]),
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
