"""The figures of the page on a Kalman filter that listens to a tide, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-tide-stream/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/stream.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/stream.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from fetch_data import STATIONS
from model import BIG, HERE, HOUR, SHOCK, STATION


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = ("unpack", "range", "spaced", "choose")  # of many.js
MISSING = -32768
MARCH_11 = 240  # hours
VIEWS = {"shake": (5.5, 8.0), "wave": (14.5, 16.0)}  # hours of 11 March
DAY = (5, 18)
WAYS = ("listen", "stop", "own", "back")
FIGURES = {
    "data": "Nineteen days at the bottom of the Pacific",
    "hands": "A tide is a few hands that turn",
    "correct": "One correction",
    "stream": "One reading at a time",
    "settle": "How sure the forecast gets",
    "surprise": "The shaking and the wave, as surprises",
    "under": "The wave without the tide, four ways",
    "named": "What the alarm was, after each reading",
    "stations": "Nineteen recorders and two earthquakes",
}


def pack(values, scale):
    """Whole numbers in base64: `values` times `scale`, with one number for a missing value."""
    whole = np.round(np.asarray(values, float) * scale)
    assert np.nanmax(np.abs(whole)) < 2**15
    return base64.b64encode(np.nan_to_num(whole, nan=MISSING).astype("<i2").tobytes()).decode()


def cut(values, hours, scale):
    start, stop = (round((MARCH_11 + h) * HOUR) for h in hours)
    return pack(values[start:stop], scale)


def recorders(figure):
    """For both days: how far each recorder is, when it rang and what it saw."""
    rings = pd.read_csv(HERE / "fits/rings.csv", dtype={"station": str})
    out = {}
    for day, start in (("11 March", BIG), ("9 March", SHOCK)):
        table = rings[rings["cause"] == f"tsunami of {day}"].pivot(index="station", columns="method", values="hour")
        km = rings.drop_duplicates("station").set_index("station")["distance_km"]
        out[day] = {}
        for station in STATIONS:
            if f"{day} {station}" not in figure:
                continue
            trace = figure[f"{day} {station}"]
            one = dict(
                km=round(km[station]),
                hours=round(table.loc[station, "filter"] - start, 3),
                trace=pack(trace, 100),
                top=round(float(np.abs(trace[140:260]).max()), 2),
            )
            if day == "11 March":
                one["cubic"] = round((table.loc[station, "cubic"] - table.loc[station, "filter"]) * 60, 2)
            out[day][station] = one
    return out


def alarms():
    """Three alarms, from ten minutes before to 30 minutes after: the height without the tide, and the four chances."""
    named, out = np.load(HERE / "fits/named.npz"), {}
    for name in ("wave", "jump", "small"):
        out[name] = dict(height=pack(named[f"{name}_height"], 100), chance=[pack(one, 1000) for one in named[f"{name}_chance"].T])
    return out


def figure_data():
    figure = np.load(HERE / "fits/figure.npz")
    height = figure["height"]  # cm from the mean of the first ten days
    whole = np.load(HERE / "data/dart.npz")
    row = list(whole["station"]).index(STATION)
    every = whole["tenth_mm"][row].astype(float)
    every[every < 0] = np.nan
    settle = pd.read_csv(HERE / "fits/settle.csv")
    crests = pd.read_csv(HERE / "fits/crests.csv", dtype={"station": str}).query("station == @STATION").set_index("method")
    late = pd.read_csv(HERE / "fits/hours.csv", dtype={"station": str}).query("station == @STATION and hours_after == 12").set_index("method")
    start, minute = int(figure["page_start"]), slice(None, None, 4)
    left = height[start : start + len(figure["page_noaa"])]
    return dict(
        all=pack((every - np.nanmean(every[: 240 * HOUR]))[::60], 0.1),
        day=cut(height, DAY, 10),
        settle=dict(k=settle["readings"].tolist(), sd=settle[["ahead_10min_cm", "ahead_1h_cm", "ahead_6h_cm"]].round(4).to_numpy().tolist()),
        surprise={view: dict(e=cut(figure["surprise"], hours, 100), large=cut(np.minimum(figure["large"], 300), hours, 100), sided=cut(figure["sided"], hours, 1000)) for view, hours in VIEWS.items()},
        under=dict(
            start=round(start / HOUR - MARCH_11, 4),
            noaa=pack(figure["page_noaa"][minute], 100),
            **{way: dict(left=pack((left - figure[f"tide_{way}"][0])[minute], 100), sd=pack(figure[f"tide_{way}"][1][minute], 100)) for way in WAYS},
            crest=dict(noaa=round(crests["noaa_cm"].iloc[0], 2), **crests["crest_cm"].loc[list(WAYS)].round(2)),
            late=late["miss_cm"].loc[list(WAYS)].round(2).to_dict(),
        ),
        named=alarms(),
        stations=recorders(figure),
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of two other reports, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", kuroshio, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_stream.md': written by geobench's reports/gp-tide-stream/draw.py.\n"
    mine = (HERE / "stream.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":")))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "stream.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(
            title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]])
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
