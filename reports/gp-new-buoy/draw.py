"""The figures of the page on groups, from the saved fits. Nothing is fitted here, but the scores of one buoy on the
grid of settings are computed again (a second).

    pixi run dvc repro reports/gp-new-buoy/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/groups.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/groups.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`,
`../gp-two-coasts/graph.js`, `../gp-ozone-hole/ozone.js` and `../gp-red-tide/zoo.js`.
"""

import base64
import json
import re
from pathlib import Path

import numpy as np
from model import (
    AXES,
    DAY,
    alone,
    belief,
    buoys,
    margins,
    quantiles,
    record,
    scores,
    share,
)


HERE = Path(__file__).parent
INTRO, KUROSHIO, COASTS, OZONE, TIDE = (
    HERE.parent / name
    for name in (
        "gp-four-forms",
        "gp-many-functions",
        "gp-two-coasts",
        "gp-ozone-hole",
        "gp-red-tide",
    )
)
BORROWED = {
    KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"),
    COASTS / "graph.js": ("mix", "onTheme"),
    OZONE / "ozone.js": ("halves",),
    TIDE / "zoo.js": ("quiet",),
}
WAYS = "alone", "same", "group"
FIGURES = {
    "data": "Twelve buoys",
    "borrow": "What the new buoy says, with and without the others",
    "shrink": "Every buoy moves towards the group",
    "next": "The next two days",
    "days": "How much the others are worth",
}


def figure_data():
    names, lat, lon, z = buoys()
    judge, one, kept = (
        json.loads((HERE / "fits/judge.json").read_text()),
        json.loads((HERE / "fits/one.json").read_text()),
        np.load(HERE / "fits/one.npz"),
    )
    order = [names.tolist().index(n) for n in one["names"]]
    end, centre, spread = one["end"], np.log(one["centre"]), one["spread"]
    # what the new buoy says after some days, alone and with the group as its prior
    grows = []
    for days in (1, 2, 4, 7, 14):
        log, row = scores(*record(z[order[0]], end - days * DAY, end)), dict(days=days)
        for way, prior in (("alone", alone()), ("group", belief(centre, spread))):
            p = share(log + prior)
            row[way] = {
                k: (m / m.max()).round(4).tolist()
                for k, m in zip(AXES, margins(p), strict=True)
            }
            row[f"{way}_range"] = quantiles(p)
        grows.append(row)
    prior = {
        k: (m / m.max()).round(4).tolist()
        for k, m in zip(AXES, margins(share(belief(centre, spread))), strict=True)
    }
    start = end - 14 * DAY
    return dict(
        names=one["names"], lat=lat[order].round(2).tolist(), lon=lon[order].round(2).tolist(), frame=[-77.5, 35.5, -65, 45.2], land=json.loads((HERE / "data/land.json").read_text()),
        waves=[[None if np.isnan(v) else round(float(np.exp(v)), 2) for v in z[b, start : end + 2 * DAY]] for b in order], start="2021-12-01", first=start * 3, week=7 * 24,
        axes={k: at.round(4).tolist() for k, at in AXES.items()}, prior=prior, grows=grows,
        alone=one["each_alone"], group=one["each_group"], season=[judge["season"][b] for b in order], centre=one["centre"],
        next={w: np.exp(np.stack([kept[f"next_{w}"][0] + s * kept[f"next_{w}"][1] for s in (0, -1.96, 1.96)])).round(3).tolist() for w in WAYS},
        table={d: {w: dict(nats=round(t[w]["nats"], 3), hold=t[w]["hold"], miss=t[w]["miss"]) for w in WAYS} for d, t in judge["table"].items()},
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of five other reports, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    names = {file: names for file, names in BORROWED.items()} | {
        INTRO / "start.js": ("cholesky", "normals")
    }
    borrowed = "\n".join(
        re.search(
            rf"^(?:const|function) {name}\b.*$", file.read_text(encoding="utf-8"), re.M
        )[0]
        for file, wanted in names.items()
        for name in wanted
    )
    top = "// The figures of 'gp_groups.md': written by geobench's reports/gp-new-buoy/draw.py.\n"
    mine = (HERE / "groups.js").read_text(encoding="utf-8")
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
        "__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False)
    )
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "groups.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(
            title=title,
            css=style,
            script=module.replace("export default", "const figures ="),
            model=json.dumps([["figure", name], ["alt", title]]),
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
