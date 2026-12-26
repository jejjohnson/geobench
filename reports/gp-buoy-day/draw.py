"""The figures of the page on truncated harmonics, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-buoy-day/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/harmonics.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/harmonics.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import json
import re

import gaussx_infer as gi
import jax.numpy as jnp
import numpy as np
import pandas as pd
from model import DAY, HALF, HERE, JUNE, looks, read


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = ("range", "spaced", "choose")  # of many.js
SHOWN = pd.Timestamp("2023-08-08"), pd.Timestamp("2023-08-14")
FIGURES = {
    "data": "A year of water temperature at one buoy",
    "cosines": "A day from a few cosines",
    "harmonics": "The periodic kernel, cut",
    "rational": "The RBF as one over a polynomial",
    "nats": "What the cuts cost",
    "split": "The slow sea, the day and the rest",
    "phase": "Two looks a day fit many days",
    "looks": "The days between two looks",
}


def numbers(values, digits=2):
    return [None if not np.isfinite(v) else round(float(v), digits) for v in values]


def figure_data():
    table = read()
    water, days = table["water"], table["wind"].resample("D").mean()
    june = (table.index >= JUNE[0]) & (table.index < JUNE[1])
    year, hidden = np.load(HERE / "fits/year.npz"), np.load(HERE / "fits/hidden.npz")
    nats = json.loads((HERE / "fits/nats.json").read_text(encoding="utf-8"))["two_weeks"]
    errors = pd.read_csv(HERE / "fits/hidden.csv", index_col="way")["to_1630_c"]
    shown = np.flatnonzero((table.index >= SHOWN[0]) & (table.index < SHOWN[1]))
    seen = shown[looks(shown) & water.iloc[shown].notna().to_numpy()]
    half = int((table.index < HALF).sum())
    curves = {name: numbers(hidden[name][shown[::3] - half]) for name in ("page", "alone", "line")}
    around = [water.iloc[shown].min(), water.iloc[shown].max()]
    return dict(
        year=numbers(water[::12], 1),
        two=numbers(water[june], 1),
        wind=numbers(days[(days.index >= JUNE[0]) & (days.index < JUNE[1])], 1),
        mean=numbers(year["mean_day"], 3),
        slow=numbers(year["slow"]),
        slow_bar=numbers(year["slow_bar"], 3),
        day=numbers(year["day"], 3),
        day_bar=numbers(year["day_bar"], 3),
        rest=numbers(year["rest"], 3),
        k=[numbers(gi.sde_autocovariance(gi.RBFSDE(jnp.ones(()), jnp.ones(()), order=p), jnp.linspace(0, 3, 61)), 4) for p in range(1, 9)],
        nats={name: [float(f"{one['nats']:.3g}") for one in nats[name]] for name in ("J", "P", "matern")},
        hidden=dict(
            curves,
            water=numbers(water.iloc[shown[::3]], 1),
            bar=numbers(hidden["page_bar"][shown[::3] - half], 3),
            looks=[[round(float((k - shown[0]) / DAY), 3), float(water.iloc[k])] for k in seen],
            first=SHOWN[0].day,
            range=[round(float(around[0]) - 0.4, 1), round(float(around[1]) + 0.2, 1)],
        ),
        errors={name: round(float(errors[name]), 3) for name in ("page", "alone", "line")},
    )


def source():
    """The module without its numbers: the tools of two other reports, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", kuroshio, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_harmonics.md': written by geobench's reports/gp-buoy-day/draw.py.\n"
    mine = (HERE / "buoy.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":")))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "harmonics.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(
            title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]])
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
