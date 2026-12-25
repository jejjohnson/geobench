"""The figures of the page on the FFT solve, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-periodic-grid/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/fft.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/fft.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from fit import SHAPE
from model import HERE, NAMES, load_runs, periodogram, ring_guess


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = ("unpack", "range", "spaced", "choose")  # of many.js
FIGURES = {
    "data": "One satellite pass, 2,608 readings",
    "matrix": "The same sixteen places, on a ring and on a line",
    "waves": "A wave comes back as itself",
    "filter": "The best guess is a filter",
    "score": "A curve through the periodogram",
    "ends": "Whom the best guess listens to near an end",
    "result": "The pass, filtered",
}


def pack(values, scale):
    """Whole numbers in base64: `values` times `scale`."""
    whole = np.round(np.asarray(values, float) * scale)
    assert np.abs(whole).max() < 2**15
    return base64.b64encode(whole.astype(np.int16).tobytes()).decode()


def figure_data():
    runs = load_runs()
    page = runs[0]
    settings = pd.read_csv(HERE / "fits/settings.csv").query("score_of == 'ring' and kernel == @SHAPE").set_index("fitted_to")[NAMES]
    best = {name: dict(zip(("size", "reach", "noise"), row.round(3).tolist())) for name, row in settings.iterrows()}
    guess, bar = ring_guess(np.log(settings.loc["page"].to_numpy(float)), page["y"], page["step"])
    power = np.maximum(periodogram(page["y"])[: page["length"] // 2 + 1], 1e-20)  # wave 0 is the mean, taken off
    waves = pd.read_csv(HERE / "fits/spectrum.csv").query("waves >= 100")
    return dict(
        **{"pass": dict(raw=pack(page["raw"], 100), guess=pack(page["mean"] + guess, 100), archive=pack(page["archive"], 100), bar=round(float(bar), 4))},
        power=pack(1000 * np.log10(power), 1),
        best=best["page"],
        summer=best["summer"],
        runs=len(runs),
        waves=[[float(f"{v:.4g}") for v in row] for row in waves[["wavelength_km", "power"]].to_numpy()],
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of two other reports, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", kuroshio, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_fft.md': written by geobench's reports/gp-periodic-grid/draw.py.\n"
    mine = (HERE / "fft.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":")))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "fft.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
