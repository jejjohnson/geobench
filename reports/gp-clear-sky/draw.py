"""The figures of the page on variational inference, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-clear-sky/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/vi.mjs`, the module with every figure that pyrox's page loads
(`docs/gp/figures/vi.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`,
`../gp-two-coasts/graph.js`, `../gp-ozone-hole/ozone.js` and `../gp-red-tide/zoo.js`. The single look and the two
neighbours are computed in the browser.
"""

import base64
import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures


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
    COASTS / "graph.js": ("mix", "onTheme", "scale"),
    OZONE / "ozone.js": ("halves",),
    TIDE / "zoo.js": ("quiet", "pdf", "cdf"),
}
WAYS = "vi", "ep", "laplace"
FIGURES = {
    "data": "The sky of each day, and the looks",
    "one": "One look and the bound of a Gaussian",
    "pair": "Two neighbours without a correlation",
    "climb": "Two ways up",
    "gap": "Against the exact answer",
    "settings": "The bound along one setting",
    "days": "One map for each day",
    "map": "The chance of a clear sky",
    "once": "Clear at least once",
}


def load(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def spot(lat, lon):
    return dict(
        lat=pack((np.asarray(lat, float) - 9.7) * 1e4, np.int16),
        lon=pack((np.asarray(lon, float) + 84) * 1e4, np.int16),
    )


def pixels(lat, lon, wanted_lat, wanted_lon):
    """Where the pixels of the fits are in the data."""
    where = {
        (float(a), float(b)): i for i, (a, b) in enumerate(zip(lat, lon, strict=True))
    }
    return np.array(
        [where[float(a), float(b)] for a, b in zip(wanted_lat, wanted_lon, strict=True)]
    )


def figure_data():
    said, rows, saved, sky = (
        load("month"),
        load("days"),
        np.load(HERE / "fits/month.npz"),
        np.load(HERE / "data/sky.npz"),
    )
    n = len(sky["lat"])
    clear, looks = (
        np.unpackbits(sky["clear"], axis=-1, count=n),
        np.unpackbits(sky["looks"], axis=-1, count=n),
    )
    cells, places = (
        pixels(sky["lat"], sky["lon"], saved["lat"], saved["lon"]),
        pixels(sky["lat"], sky["lon"], saved["place_lat"], saved["place_lon"]),
    )
    saw = np.full((len(clear), len(places)), -1)
    for (day, slot), seen in zip(sky["passes"], looks, strict=True):
        if sky["known"][day, slot]:
            saw[day] = np.where(seen[places] == 1, clear[day, slot, places], saw[day])
    main = said["main"]
    climb = {
        f"natural_{r}": v
        for r, v in said["natural"].items()
        if r in ("1.0", "0.7", "0.1")
    } | {k: said["plain"][k]["path"] for k in ("white_0.03", "raw_0.01")}
    top = main["against"]["vi"]["value"]
    # all paths start at the prior; a natural step is counted from there
    climb = {
        k: [
            round(top - v, 5)
            for v in (([climb["white_0.03"][0]] + path) if k[0] == "n" else path)
        ]
        for k, path in climb.items()
    }
    edges = np.linspace(0.5, 0.85, 50)
    kept = [r for r in rows if r["fits"]]
    return dict(
        lines=json.loads((HERE / "data/land.json").read_text()), cells=spot(saved["lat"], saved["lon"]), spots=spot(saved["place_lat"], saved["place_lon"]),
        sky=base64.b64encode(np.packbits(clear[:, 1, cells], axis=-1).tobytes()).decode(), saw=pack(saw, np.int8),
        share=[round(float(v), 4) if k else None for v, k in zip(clear[:, 1].mean(1), sky["known"][:, 1], strict=True)], **{"pass": sorted({int(d) for d, s in sky["passes"] if sky["known"][d, s]})},
        one=dict(mean=main["mean"], size=round(float(np.hypot(main["size"], main["weather"])), 4)), climb=climb,
        gap=dict(exact=pack(1000 * saved["exact"], np.int16), y=(saved["y"] > 0).astype(int).tolist(), off={w: pack(1000 * (saved[w] - saved["exact"]), np.int16) for w in (*WAYS, "alone")}, sd={w: pack(1000 * saved[f"{w}_sd"] / saved["exact_sd"], np.int16) for w in (*WAYS, "alone")}, said={w: {k: v[k] for k in ("rms", "worst", "sd", "total")} for w, v in main["against"].items()}),
        along={k: [{a: round(b, 3) for a, b in r.items() if a != "error"} for r in rows_] for k, rows_ in said["along"].items()},
        days=[dict(share=round(r["share"], 4), **{w: dict(km=r["fits"][w]["km"], over=round(r["fits"][w]["value"] - r["fits"][w]["exact"], 3), **{k: round(r["fits"][w][k], 4) for k in ("middle", "low", "high")}) for w in WAYS}) for r in kept],
        chance={w: pack(100 * saved[f"chance_{w}"], np.int8) for w in ("vi", "exact", "laplace")} | dict(sd=pack(100 * saved["chance_sd_vi"], np.int8), season=pack(100 * saved["season"], np.int8)),
        area=dict(edges=edges.round(4).tolist(), v={w: (np.histogram(saved[f"share_{w}"], edges)[0] / len(saved[f"share_{w}"])).round(4).tolist() for w in ("exact", "vi", "laplace")}, season=said["season"], days=said["days"]),
        once=[{k: v if k == "day" else round(v, 4) for k, v in r.items()} for r in said["once"]],
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_vi.md", [HERE / "vi.js"], BORROWED),
        figure_data(),
    )
    print(write_figures(HERE / "html", "vi", module, FIGURES, INTRO / "start.css"))
