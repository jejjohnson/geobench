"""The figures of the unknowns, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-every-unknown/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/unknowns.mjs`, the module with every figure
that pyrox's pages load (`docs/gp/figures/unknowns.mjs`). The small tools that draw a slider, a plot or
a legend, and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from model import HERE, NODES, load, project, readings


INTRO = HERE.parent / "gp-four-forms"
FIGURES = {
    "drift": "Seventy-two floats go under the ice",
    "joint": "One model, and what we took as known",
    "known": "The usual map",
    "slope": "A trend on its own, and next to a GP",
    "ridge": "Many settings fit",
    "lost": "Where was the float?",
    "noise": "Noise that varies",
    "gap": "A gap with a reason",
    "switches": "Open the unknowns one by one",
}
SHOWN = 60  # draws of a float's path


def pack(values, scale=1, kind=np.int16):
    """Whole numbers in base64: `values` times `scale`."""
    return base64.b64encode(
        np.round(np.asarray(values, float) * scale).astype(kind).tobytes()
    ).decode()


def rounded(values, digits):
    return np.round(np.asarray(values, float), digits).tolist()


def land():
    """Which cells of a 20 km grid are land or ice shelf."""
    floor = pd.read_csv(HERE / "data/floor.csv")
    at = project(floor["lon"].to_numpy(), floor["lat"].to_numpy())
    east, north = np.meshgrid(np.arange(-1840, 1761, 20.0), np.arange(-960, 841, 20.0))
    grid = np.stack([east.ravel(), north.ravel()], -1)
    nearest = np.concatenate(
        [
            ((part[:, None] - at[None]) ** 2).sum(-1).argmin(1)
            for part in np.array_split(grid, 40)
        ]
    )
    return floor["height_m"].to_numpy()[nearest] > 0


def tracks(table):
    """Every position of the mapped floats around the winter."""
    floats, _ = load()
    rows = floats[
        floats["float"].isin(table["float"]) & floats["day"].between(-300, 210)
    ].copy()
    rows["who"] = rows["float"].astype("category").cat.codes
    return dict(
        east=pack(rows["east"]),
        north=pack(rows["north"]),
        day=pack(rows["day"]),
        who=pack(rows["who"], 1, np.uint8),
        fix=pack(rows["fixed"], 1, np.uint8),
    )


def lost_floats(table, mean, factor, places):
    """The floats without a fix whose place the temperature pins down most, with draws before and after."""
    rng, found = np.random.default_rng(0), []
    for name, rows in table[~table["fixed"]].groupby("float"):
        i = rows.index.to_numpy()
        if len(i) < 4:
            continue
        before = mean[i] + factor[np.ix_(i, i)] @ rng.standard_normal(
            (SHOWN, len(i), 2)
        )
        after = places[-SHOWN:, i]
        spread = [
            np.sqrt(np.sum(factor[i] ** 2, 1).mean()),
            np.sqrt(places[:, i].var(0).mean()),
        ]
        found.append((spread[1], dict(name=int(name), gap=round(float(rows["gap"].mean())), temp=rounded(rows["t300"], 3), file=rounded(rows[["east", "north"]], 0),
            before=pack(before, 10), after=pack(after, 10), sdBefore=round(spread[0]), sdAfter=round(spread[1]))))  # fmt: skip
    found.sort(key=lambda pair: pair[0])
    return [
        found[k][1] for k in (2, len(found) // 2, 8, len(found) - 3, 5, len(found) // 3)
    ]


def figure_data():
    table, mean, factor = readings()
    with np.load(HERE / "fits/maps.npz") as saved:
        fit = {key: saved[key] for key in saved.files}
    with np.load(HERE / "fits/ridge.npz") as saved:
        ridge = {key: saved[key] for key in saved.files}
    gaps, when = (
        pd.read_csv(HERE / "fits/gaps.csv"),
        pd.read_csv(HERE / "fits/when.csv").median(),
    )
    names = [key[5:] for key in fit if key.startswith("mean_")]
    maps = {name: dict(mean=pack(fit[f"mean_{name}"], 1000), sd=pack(fit[f"sd_{name}"], 1000), slope=rounded(fit[f"slope_{name}"], 4),
        settings=[[float(f"{v:.4g}") for v in row] for row in np.percentile(fit[f"settings_{name}"][:, :3], [5, 50, 95], axis=0)]) for name in names}  # fmt: skip
    draws = fit["settings_1100"][::5, :2]
    one = gaps.iloc[int(np.argmax(gaps["ignored"] - gaps["truth"]))]
    logs = np.log([one["ignored_low"] + 1.93, one["ignored_high"] + 1.93])
    along = np.arange(-900, 801, 50)

    def band(name):
        low, middle, high = np.percentile(
            [np.exp(np.interp(along, NODES, np.log(r))) for r in fit[f"rough_{name}"]],
            [5, 50, 95],
            axis=0,
        )
        return dict(low=rounded(low, 4), mid=rounded(middle, 4), high=rounded(high, 4))

    on_ridge = np.exp(np.percentile(np.log(draws), [4, 96], axis=0))
    return dict(
        readings=dict(east=rounded(table["east"], 1), north=rounded(table["north"], 1), temp=rounded(table["t300"], 4)),
        sea=base64.b64encode(np.packbits(fit["sea"])).decode(), land=base64.b64encode(np.packbits(land())).decode(), tracks=tracks(table),
        maps=maps, slope=dict(plain=rounded(fit["plain"], 4), gp=rounded(fit["slope"], 4)),
        ridge=dict(size=rounded(ridge["size"], 4), width=rounded(ridge["width"], 2), score=pack(np.maximum(ridge["score"] - fit["score_trend"], -300), 100), best=float(fit["score_trend"]),
            noise=float(ridge["noise"]), at=rounded(fit["with_trend"][:2], 3), draws=rounded(draws, 3), low=rounded(on_ridge[0], 3), high=rounded(on_ridge[1], 3)),
        lost=lost_floats(table, mean, factor, fit["places_1111"]), noise=dict(at=along.tolist(), even=float(fit["known"][2]), file=band("1101"), open=band("1111")),
        gap=dict(mean=float(logs.mean()), sd=float(np.diff(logs)[0] / 3.29), truth=float(one["truth"]), limit=float(when["limit"]), width=float(when["width"])),
    )  # fmt: skip


def source():
    """The module without its numbers: the introduction's tools, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    top = "// The figures of the 'gp_unknowns*.md' pages: written by geobench's reports/gp-every-unknown/draw.py.\n"
    mine = (HERE / "unknowns.js").read_text(encoding="utf-8")
    return "\n".join(
        [
            top + "const DATA = JSON.parse(`__DATA__`);",
            colours,
            tools,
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
    (folder / "unknowns.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(
            title=title,
            css=style,
            script=module.replace("export default", "const figures ="),
            model=json.dumps([["figure", name], ["alt", title]]),
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
