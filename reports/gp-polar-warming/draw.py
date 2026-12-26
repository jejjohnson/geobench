"""The figures of the page on harmonics as inducing features, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-polar-warming/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/harmonic_features.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/harmonic_features.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/`), and four more come from the Kuroshio's (`../gp-many-functions/many.js`).
"""

import base64
import json
import re

import numpy as np
from model import DAYS, HERE, Cap, Waves, day_of, harmonics, on_sphere, readings, settings, summary


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = ("unpack", "range", "spaced", "choose")  # of many.js
FIGURES = {
    "data": "The temperature 31 km up, from the bending of radio signals",
    "walls": "Waves need room at the ends",
    "harmonics": "The patterns of a sphere, and what the kernel gives them",
    "gap": "The gap, for harmonics and for places",
    "readings": "The same waves, read in two ways",
    "patch": "One day, exactly and from the summary",
    "cap": "Mixtures that live in a cap",
    "hidden": "Hide a mission, and predict it",
    "result": "The polar warming",
    "cost": "What it costs",
}
A_DAY = 700  # readings drawn for each day
WAYS = {
    "belt": ("Mean of the day in a belt of 10°", "rule"),
    "nearest": ("The nearest reading", "rule"),
    "days": ("Each day alone, exact", "ink"),
    "small": ("{small} harmonics × waves, own settings", "f4"),
    "large": ("{large} harmonics × waves, own settings", "f4"),
    "large_thin": ("{large}, settings of the exact fit", "f4"),
    "large_prior": ("The same {large} as the prior (9.4)", "f1"),
    "north": ("{north} for the cap, own settings", "f3"),
}


def pack(values, scale, kind, zero=0.0):
    whole = np.round((np.asarray(values, float) - zero) * scale)
    limits = np.iinfo(kind)
    assert whole.min() >= limits.min and whole.max() <= limits.max, (whole.min(), whole.max())
    return base64.b64encode(whole.astype(kind).tobytes()).decode()


def saved(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def the_cap():
    """Some of the mixtures on a grid, and how much of each one is inside."""
    cap, lat, lon = Cap(24, Waves(0, 1, 0), settings("north")), np.arange(-90, 91, 6.0), np.arange(0, 360, 8.0)
    shown = [0, 1, 2, 5, 10, 20, 40, 60, 80, 100, 120, cap.S - 1, 160, 200]
    grid = on_sphere(*(g.ravel() for g in np.meshgrid(lat, lon, indexing="ij")))
    maps = harmonics(grid, 24) @ cap.all[:, shown]
    return dict(
        lat=lat.tolist(),
        lon=lon.tolist(),
        shown=shown,
        kept=cap.S,
        all=len(cap.inside),
        inside=np.clip(cap.inside[:300], 0, 1).round(4).tolist(),
        maps=pack((maps / np.abs(maps).max(0)).T, 127, np.int8),
    )


def figure_data():
    places, days, kelvin, _ = readings()
    lat, lon = np.degrees(np.arcsin(places[:, 2])), np.degrees(np.arctan2(places[:, 1], places[:, 0]))
    rng, day = np.random.default_rng(0), day_of(days)
    some = np.concatenate([rng.permutation(np.flatnonzero(day == d))[:A_DAY] for d in range(DAYS)])
    one, line, pole, hidden = saved("compare_day"), saved("compare_line"), saved("pole"), saved("hidden")
    M = dict(small=f"{summary('small').M:,}", large=f"{summary('large').M:,}", north=f"{pole['north']['numbers']:,}")
    rooms = [
        [{**r, "mean": (np.array(r["mean"]) + line["middle"]).round(1).tolist(), "gap": round(r["gap"], 3)} for r in line["rows"] if r["room"] == room]
        for room in (0, 8)
    ]
    with np.load(HERE / "fits/compare_day.npz") as maps, np.load(HERE / "fits/pole.npz") as cap:
        middle = kelvin.mean()
        day_maps = dict(
            lat=maps["lat"].tolist(), lon=maps["lon"].tolist(), means=pack(np.clip(maps["means"] + middle, 180, 265), 3, np.uint8, 180), rows=one["maps"]
        )
        u, s = cap["north_cap"]
        warming = dict(
            lat=cap["north_lat"].tolist(), lon=cap["north_lon"].tolist(), mean=pack(np.clip(cap["north_mean"], 180, 265), 3, np.uint8, 180), bar=pack(np.minimum(cap["north_bar"], 10), 25, np.uint8),
            times=cap["times"].tolist(), cap=[u.round(2).astype(float).round(2).tolist(), s.astype(float).round(3).tolist()], counted=cap["counted"][1].round(2).tolist(),
            span=[int(np.floor((u - 2 * s).min() / 10) * 10), int(np.ceil((u + 2 * s).max() / 10) * 10)],
        )  # fmt: skip
        counted = [[int(n), round(float(v), 2)] for n, v in zip(np.bincount(day, minlength=DAYS), cap["counted"][1], strict=True)]
    return dict(
        N=len(kelvin), readings=one["readings"], large=summary("large").M, land=json.loads((HERE / "data/land.json").read_text()),
        lat=pack(lat[some], 100, np.int16), lon=pack(lon[some], 100, np.int16), T=pack(kelvin[some], 100, np.uint16), d=pack(day[some], 1, np.uint8), days=counted,
        line=dict(F=[r["F"] for r in rooms[0]], days=np.round(line["days"], 3).tolist(), kelvin=(np.array(line["kelvin"]) + line["middle"]).round(1).tolist(), new=line["new"], exact=[(np.array(line["exact"][0]) + line["middle"]).round(1).tolist(), np.round(line["exact"][1], 2).tolist()], rows=rooms),
        gap=[{k: round(v, 1) for k, v in row.items() if not k.endswith("condition")} for row in one["gaps"]],
        fitted=[dict(M=r["M"], bound=np.round(r["bound"], 3).tolist(), prior=np.round(r["prior"], 3).tolist()) for r in one["fitted"]],
        exact=[one["settings"][k] for k in ("size", "reach", "noise")],
        day=day_maps, cap=the_cap(), pole=warming,
        hidden=[dict(name=name.format(**M), colour=colour, rows={k: [round(v["error"], 3), v.get("inside")] for k, v in hidden[way].items()}) for way, (name, colour) in WAYS.items()],
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of two other reports, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", kuroshio, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_harmonic_features.md': written by geobench's reports/gp-polar-warming/draw.py.\n"
    mine = (HERE / "sphere.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "harmonic_features.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(
            title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]])
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({path.name: path.stat().st_size for path in sorted(folder.iterdir())})
