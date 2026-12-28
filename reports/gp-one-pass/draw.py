"""The figures of the page on best values against averages, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-one-pass/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/ridge.mjs`, the module with every figure that pyrox's
page loads (`docs/gp/figures/ridge.mjs`). The small tools that draw a slider, a plot or a legend, and the styles,
are the introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from
`../gp-many-functions/many.js`, `../gp-two-coasts/graph.js`, `../gp-ozone-hole/ozone.js` and `../gp-red-tide/zoo.js`.
"""

import base64
import json
import re
from pathlib import Path

import numpy as np
from model import PRIORS, SIZE, WIDTH, belief, passes, quantiles, scores, share
from scipy.interpolate import CubicSpline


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
WAYS = "evidence", "best", "ours", "wide"
FIGURES = {
    "data": "One pass over the Mozambique Channel",
    "ridge": "How well each pair of settings fits",
    "modes": "One belief, two best values",
    "priors": "Three priors",
    "next": "The next 240 km",
    "ranges": "The settings from each visit alone",
}


def pack(values, by):
    values = np.round(np.asarray(values, float) * by)
    if abs(values).max() > 32767:
        raise ValueError("a number does not fit into 16 bits")
    return base64.b64encode(values.astype(np.int16).tobytes()).decode()


def hill(p):
    return (p / p.max()).round(4).tolist()


def figure_data():
    said, one, z, more, raw = (
        json.loads((HERE / "fits/passes.json").read_text()),
        json.loads((HERE / "fits/one.json").read_text()),
        np.load(HERE / "fits/passes.npz"),
        np.load(HERE / "fits/one.npz"),
        np.load(HERE / "data/passes.npz"),
    )
    rows, wide, tall = [], (WIDTH > 20) & (WIDTH < 1600), (SIZE > 2) & (SIZE < 150)
    for (cycle, x, y, n), r in zip(passes(), said["passes"], strict=True):
        day = np.datetime64("1950-01-01") + np.timedelta64(
            int(raw["day"][raw["cycle"] == cycle][0]), "D"
        )
        lost = z[f"{cycle}_score"].max() - z[f"{cycle}_score"]
        score = np.minimum(255, 20 * lost[np.ix_(tall, wide)]).astype(np.uint8)
        rows.append(
            dict(
                cycle=cycle,
                date=str(day),
                n=n,
                x=pack(x, 10),
                y=pack(y, 100),
                best=r["best"],
                ours=r["ours"],
                score=base64.b64encode(score.tobytes()).decode(),
                out={
                    w: [pack(np.minimum(v, 1600), 20) for v in z[f"{cycle}_{w}"]]
                    for w in WAYS
                },
            )
        )
    # the width of one pass, for each prior: from its scores on the whole grid, since each prior has its own noise
    x, y, n = next(q[1:] for q in passes() if q[0] == one["cycle"])
    score = scores(x[:n], y[:n])
    of = {name: share(score + belief(q)).sum((0, 2)) for name, q in PRIORS.items()}
    p = of["ours"]
    per_km = p / WIDTH
    fine = np.geomspace(20, 2000, 400)
    smooth = lambda q: np.exp(
        CubicSpline(np.log(WIDTH), np.log(np.maximum(q, 1e-300)))(np.log(fine))
    )
    a, b = smooth(p), smooth(per_km)
    middle = np.exp(np.interp(0.5, np.cumsum(p) - p / 2, np.log(WIDTH)))
    modes = dict(
        width=fine.round(2).tolist(),
        per_km=hill(b),
        per_log=hill(a),
        mode_km=float(fine[b.argmax()]),
        mode_log=float(fine[a.argmax()]),
        median=float(middle),
    )
    for name, q in of.items():  # the curve and the range below it are one posterior
        np.testing.assert_allclose(
            quantiles(q, WIDTH), one[name]["grid"]["width"], 1e-6
        )
    k = WIDTH > 20
    priors = {
        n: dict(
            at=WIDTH[k].round(2).tolist(),
            post=hill(of[n][k]),
            prior=hill(
                np.exp(
                    -0.5
                    * (np.log(WIDTH[k] / PRIORS[n]["width"][0]) / PRIORS[n]["width"][1])
                    ** 2
                )
            ),
            range=one[n]["grid"]["width"],
        )
        for n in PRIORS
    }
    k = more["flat_width"] > 20
    priors["flat"] = dict(
        at=more["flat_width"][k].round(1).tolist(),
        post=hill(np.exp(more["flat_log"][k])),
        ends=list(one["flat"].values()),
    )
    keep = raw["cycle"] == one["cycle"]
    lon, lat = raw["lon"][keep], raw["lat"][keep]
    part = lambda low, high: (
        np.column_stack([lon, lat])[(lat > low) & (lat < high)][::4].round(2).tolist()
    )
    return dict(
        cycle=one["cycle"], passes=rows, frame=[32, -27, 51, -11], land=json.loads((HERE / "data/land.json").read_text()), track=dict(fit=part(-24, -20.5), hide=part(-20.5, -18.3)),
        grid=dict(size=SIZE[tall].round(3).tolist(), width=WIDTH[wide].round(2).tolist()), together=list(said["together"].values()), modes=modes, priors=priors, judge={w: said["ways"][w]["all"] for w in WAYS}, covers=said["covers"]["ours"],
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
    top = "// The figures of 'gp_ridge.md': written by geobench's reports/gp-one-pass/draw.py.\n"
    mine = (HERE / "ridge.js").read_text(encoding="utf-8")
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
    (folder / "ridge.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(
            title=title,
            css=style,
            script=module.replace("export default", "const figures ="),
            model=json.dumps([["figure", name], ["alt", title]]),
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
