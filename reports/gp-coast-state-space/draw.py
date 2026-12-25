"""The figures of the coast, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-coast-state-space/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/coast.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/coast.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/`); the colours of a map are the Kuroshio's (`../gp-many-functions/many.js`).
"""

import json
import re

import numpy as np
import pandas as pd

import model


HERE = model.HERE
INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
FIGURES = {
    "start": "Twelve gauges, one above the other",
    "step": "One wave, some days later",
    "kernel": "A kernel that leans",
    "ahead": "The next twelve days at South Beach",
    "lead": "The error against the days ahead",
    "jump": "A jump that was planted at North Spit",
    "real": "The alarm on the real record",
}
BORROWED = ("range", "spaced", "choose", "rgb", "palette", "css", "spot")  # of many.js
WINDOW, PAST = 90, 25  # days
PLACE = "South Beach"
EVERY = 7  # days between two points of the 20-year curves


def rounded(values, digits=1):
    """Lists with None for what is missing."""
    values = np.round(np.asarray(values, float), digits)
    return np.where(np.isfinite(values), values, None).tolist()


def weekly(gain):
    """The highest value of each week, so that a peak of one day is not lost."""
    return np.stack([gain[i : i + EVERY].max(axis=0) for i in range(0, len(gain), EVERY)])


def surprise(sea, run, y):
    """The score of every day, up to a constant."""
    square, log_det, _ = model.surprises(sea, run, y).T
    return -0.5 * (square + log_det)


def window(table, settings):
    """The 90 days of the hidden years on which the travel gains the most."""
    y = table.to_numpy()
    travel, stand = ((sea := model.coast(settings[way]["settings"]), surprise(sea, model.filter(sea, y), y))[1] for way in ("north", "stand"))
    gain = np.convolve(travel - stand, np.ones(WINDOW), "valid")
    gain[: np.flatnonzero(table.index > model.LAST_FIT_DAY)[0]] = -np.inf
    first = int(gain.argmax())
    return dict(first=str(table.index[first].date()), y=rounded(y[first : first + WINDOW + 1]))


def evenings(table):
    """Three evenings at one gauge: where the travel helps most, where it changes nothing, and where it hurts most."""
    g, y = list(table.columns).index(PLACE), table.to_numpy()
    with np.load(HERE / "fits/forecasts.npz") as saved:
        days, came = saved["days"], saved["came"][:, :, g]
        said = {way: (saved[f"{way}_said"][:, :, g], saved[f"{way}_bar"][:, :, g]) for way in ("north", "stand", "alone")}
    gain = ((said["stand"][0] - came) ** 2 - (said["north"][0] - came) ** 2)[1:7].mean(axis=0)
    order = np.argsort(np.where(np.isfinite(gain), gain, np.nanmedian(gain)))
    out = []
    for i in (order[-1], order[len(order) // 2], order[0]):
        d = days[i]
        out.append(dict(date=str(table.index[d].date()), past=rounded(y[d - PAST + 1 : d + 1, g]), came=rounded(came[:, i])) | {way: [rounded(m[:, i], 2), rounded(b[:, i], 2)] for way, (m, b) in said.items()})
    return out


def figure_data():
    table = model.anomalies()
    settings = json.loads((HERE / "fits/settings.json").read_text())
    scores = pd.read_csv(HERE / "fits/forecast.csv")
    jumps = json.loads((HERE / "fits/jumps.json").read_text())
    with np.load(HERE / "fits/jumps.npz") as saved:
        example = {k: rounded(saved[f"example_{k}"].T, 2) for k in ("drift", "alone")}
        sizes = {k: rounded(saved[f"example_size_{k}"].T, 1) for k in ("drift", "alone")}
        planted = saved["planted"]
        real = {k: rounded(weekly(saved[f"real_{k}"]).T, 1) for k in ("north", "drift")}
    g = list(table.columns).index(jumps["example"]["gauge"])
    return dict(
        places=model.KM.tolist(), names=list(table.columns), sea=settings["north"]["settings"],
        start=window(table, settings), ahead=evenings(table),
        rmse={way: rounded(one.sort_values("lead")["north"], 2) for way, one in scores.groupby("way")},
        jump=jumps["example"] | dict(g=g, y=rounded(planted[:, g]), gain=example, said=sizes),
        real=dict(first=str(table.index[0].date()), every=EVERY, gain=real, best=jumps["real"]),
    )  # fmt: skip


def source():
    """The module without its numbers: the introduction's tools, the Kuroshio's colours, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", kuroshio, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_coast.md': written by geobench's reports/gp-coast-state-space/draw.py.\n"
    mine = (HERE / "coast.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "coast.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({path.name: path.stat().st_size for path in sorted(folder.iterdir())})
