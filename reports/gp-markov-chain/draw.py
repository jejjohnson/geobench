"""The figures of the page on a Markov chain, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-markov-chain/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/chain.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/chain.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from fit import two_years
from model import HERE


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = ("unpack", "range", "spaced", "choose")  # of many.js
FIGURES = {
    "data": "One buoy, one satellite and a long silence",
    "matrices": "The same twelve days, written twice",
    "neighbours": "Only the nearest known day on each side counts",
    "add": "Every reading is an addition",
    "sweep": "One sweep forward, one back",
    "score": "The score against the memory",
    "result": "The silent months, filled in",
    "hidden": "Hide good days, and predict them",
}


def pack(values, scale):
    """Whole numbers in base64: `values` times `scale`."""
    whole = np.round(np.asarray(values, float) * scale)
    assert np.abs(whole).max() < 2**15
    return base64.b64encode(whole.astype(np.int16).tobytes()).decode()


def below(score):
    return (score - score.max()).round(3).tolist()


def figure_data():
    table, season, offset, _ = two_years()
    years = pd.read_csv(HERE / "fits/years.csv")
    memory = pd.read_csv(HERE / "fits/memory.csv")
    scores = pd.read_csv(HERE / "fits/scores.csv")
    night = table["satellite"].to_numpy()
    seen = np.flatnonzero(np.isfinite(night))
    return dict(
        buoy=[None if np.isnan(v) else round(v, 2) for v in table["buoy"].tolist()],
        season=season.round(3).tolist(),
        sat=[[int(t), round(float(night[t]), 2)] for t in seen],
        offset=round(float(offset), 3),
        memory=dict(days=memory["memory_days"].round(3).tolist(), page=below(memory["both"]), record=below(memory["record"])),
        years={name: dict(mean=pack(years[f"mean_{name}"], 1000), sd=pack(years[f"sd_{name}"], 1000)) for name in ("buoy", "satellite", "both")},
        hidden=dict(days=sorted(scores["days"].unique().tolist()), error={name: part.sort_values("days")["error_c"].round(5).tolist() for name, part in scores.groupby("method")}),
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of two other reports, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", kuroshio, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_chain.md': written by geobench's reports/gp-markov-chain/draw.py.\n"
    mine = (HERE / "chain.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":")))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "chain.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
