"""The figures of many functions, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-many-functions/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/many.mjs`, the module with every figure that
pyrox's pages load (`docs/gp/figures/many.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from model import HERE, NAMES, readings, tuned


INTRO = HERE.parent / "gp-four-forms"
FIGURES = {
    "start": "Seven satellites and thirteen buoys",
    "matrix": "One big covariance",
    "share": "Temperature shares the map of the height",
    "push": "One buoy moves the height",
    "back": "One satellite, with and without the buoys",
    "hidden": "Hide a buoy, and predict where it went",
    "bend": "From height to temperature",
    "walk": "A walk across the front",
    "together": "Switch the ties on and off",
}
SCALES = dict(
    height=100,
    warmth=1000,
    stack=1000,
    east=10000,
    north=10000,
    one=100,
    ratio=1000,
    noaa=1000,
)


def pack(values, scale=1):
    """Whole numbers in base64: `values` times `scale`."""
    whole = np.round(np.asarray(values, float) * scale)
    assert np.abs(whole).max() < 2**15
    return base64.b64encode(whole.astype(np.int16).tobytes()).decode()


def rounded(values, digits):
    return np.round(np.asarray(values, float), digits).tolist()


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def open_npz(name):
    with np.load(HERE / "fits" / name) as saved:
        return {key: saved[key] for key in saved.files}


def figure_data():
    heights, buoys = readings()
    grid = pd.read_csv(HERE / "data/temperature.csv")
    noaa, level, level_c = (
        grid["temp_c"].to_numpy(),
        heights["height_cm"].mean(),
        buoys["temp_c"].mean(),
    )
    fit, second, ratio, one = (
        open_npz("maps.npz"),
        open_npz("stack.npz"),
        open_npz("ratio.npz"),
        open_npz("one_satellite.npz"),
    )
    scores = pd.read_csv(HERE / "fits/scores.csv").set_index("ties")
    settings = scores[list(NAMES)].astype(float)

    maps = {
        "noaa": noaa,
        "stack": second["sigma"] + level_c,
        "stack_sd": second["sigma_sd"],
    }
    for key, values in fit.items():
        if key.startswith(("east_sd", "north_sd")):
            continue
        maps[key] = values + (
            0
            if "_sd_" in key
            else dict(height=level, warmth=level_c).get(key.split("_")[0], 0)
        )
    maps |= {f"ratio_{i}": row for i, row in enumerate(ratio["map"])}
    maps |= {
        "one_without": one["without"],
        "one_with": one["with_buoys"],
        "one_sd_without": one["without_sd"],
        "one_sd_with": one["with_buoys_sd"],
    }

    left = pd.read_csv(HERE / "fits/left_out.csv", dtype=dict(ties=str))
    left = left[left["hidden"] == "group"]
    current = left[left["kind"] != "warmth"]
    # the rows of a hidden group come in the order of the buoys' table, first the east and then the north
    guess = {
        name: {key: np.empty(len(buoys)) for key in "uv"} for name in ("alone", "tied")
    }
    for name, ties in (("alone", "00"), ("tied", "01")):
        for g, rows_ in current[current["ties"] == ties].groupby("group"):
            for key, kind in (("u", "east"), ("v", "north")):
                guess[name][key][buoys["group"].to_numpy() == g] = rows_.loc[
                    rows_["kind"] == kind, "guess"
                ]
    table = (
        pd.read_csv(HERE / "fits/one_satellite.csv").set_index("satellite").loc["c2n"]
    )
    some = np.arange(0, len(grid), 4)
    names = {name: k + 1 for k, name in enumerate(buoys["buoy"].unique())}
    pairs = ["00", "01", "10", "11"]
    return dict(
        heights=dict(lon=pack(heights["lon"], 100), lat=pack(heights["lat"], 100), day=pack(heights["day"], 100), cm=pack(heights["height_cm"], 10), sat=heights["satellite"].tolist()),
        buoys=dict(lon=rounded(buoys["lon"], 3), lat=rounded(buoys["lat"], 3), day=rounded(buoys["day"], 2), u=rounded(buoys["east_ms"], 3), v=rounded(buoys["north_ms"], 3), temp=rounded(buoys["temp_c"], 2),
            drogue=buoys["drogue"].astype(int).tolist(), group=buoys["group"].tolist(), name=[names[b] for b in buoys["buoy"]]),
        grid=dict(cell=pack(np.floor((grid["lat"] - 30) * 4) * 48 + np.floor((grid["lon"] - 141) * 4))),
        maps={key: dict(values=pack(values, SCALES[key.split("_")[0]]), scale=SCALES[key.split("_")[0]]) for key, values in maps.items()},
        settings=dict(sea=rounded(tuned(), 3), ratio=float(settings.loc["11", "ratio"]), noise=float(settings.loc["01", "noise_current"]), mixed=rounded(settings.loc["11", ["own", "own_wide"]], 3), alone=rounded(settings.loc["00", ["own", "own_wide"]], 3),
            stray=rounded(settings.loc["01", ["stray", "stray_wide"]], 3), current=rounded(settings.loc["00", ["stray", "stray_wide"]], 3)),
        ratio=dict(ratio=rounded(ratio["ratio"], 2), score=rounded(ratio["score"], 2), own=rounded(ratio["own"], 3), error=rounded(ratio["error"], 3)),
        one={"name": "c2n", "without": float(table["without"]), "with": float(table["with_buoys"])},
        hidden={name: {key: rounded(values, 3) for key, values in part.items()} for name, part in guess.items()},
        curve=dict(mean=rounded(second["line_sigma"] + level_c, 2), sd=rounded(second["line_sigma_sd"], 2), buoyH=rounded(second["height_at_buoys"] + level, 1), seenH=rounded(second["height"][some] + level, 1), seenT=rounded(noaa[some], 2)),
        errors=dict(warmth={**{t: round(rms(fit[f"warmth_{t}"] + level_c - noaa), 4) for t in pairs}, "stack": round(rms(second["sigma"] + level_c - noaa), 4)}, current={t: round(rms((current["truth"] - current["guess"])[current["ties"] == t]), 4) for t in pairs}),
    )  # fmt: skip


def source():
    """The module without its numbers: the introduction's tools, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    normals = re.search(r"^function normals.*$", intro, re.M)[0]
    top = "// The figures of the 'gp_many*.md' pages: written by geobench's reports/gp-many-functions/draw.py.\n"
    mine = (HERE / "many.js").read_text(encoding="utf-8")
    return "\n".join(
        [
            top + "const DATA = JSON.parse(`__DATA__`);",
            colours,
            tools,
            normals,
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
    (folder / "many.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(
            title=title,
            css=style,
            script=module.replace("export default", "const figures ="),
            model=json.dumps([["figure", name], ["alt", title]]),
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
