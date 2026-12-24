"""The figures of the introduction to the GP tutorials, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-four-forms/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/start.mjs`, the module with every figure
that pyrox's pages load (`docs/gp/figures/start.mjs`).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
TITLES = {
    "ring": "Ten days of sea level on a ring around Antarctica",
    "ring-map": "The readings, and the map through them",
    "pair": "What one reading says about another place",
    "taps": "Add readings one at a time",
    "dials": "Beat the best score",
    "matrices": "One process, four matrices",
    "waves": "The map as a sum of waves",
    "walk": "The walk out and the walk back",
    "others": "Five more satellites",
    "clock": "The time for one score",
    "choose": "Which form fits your data",
}
# what a figure needs beyond the readings, so that no file carries the rest
NEEDS = {
    "ring": ["land"],
    "ring-map": ["land"],
    "others": ["others", "after", "afterSd"],
    "clock": ["times"],
    "choose": ["times"],
}
PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
{css}
body {{ background: var(--paper); color: var(--ink); margin: 1.2rem auto; padding: 0 16px; max-width: 48rem; }}
h1 {{ font: 600 1.15rem var(--display); }}
</style>
</head>
<body>
<h1>{title}</h1>
<div id="figure"></div>
<script type="module">
{script}
figures.render({{ model: new Map({model}), el: document.getElementById("figure") }});
</script>
</body>
</html>
"""


def numbers(values, digits):
    return [round(float(v), digits) for v in values]


def land():
    """The coastlines seen from above the pole, 0° E up, in degrees from the pole."""
    shapes = []
    for ring in json.loads((HERE / "data/land.json").read_text(encoding="utf-8")):
        lon, lat = np.array(ring, float)[:, :2].T
        keep = (lat > -89.9) & (
            (np.abs(np.abs(lon) - 180) > 1e-6) | (lat > -60)
        )  # the seam at the pole
        away, turn = 90 + np.minimum(lat[keep], -12), np.radians(lon[keep])
        points = np.stack([away * np.sin(turn), -away * np.cos(turn)], 1)
        thin = [points[0]]
        for point in points[1:]:
            if np.hypot(*(point - thin[-1])) > 0.45:
                thin.append(point)
        x, y = np.array(thin).T
        area = abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))) / 2
        if len(thin) >= 4 and area >= 0.35:
            shapes.append(numbers(np.ravel(thin), 1))
    return shapes


def figure_data():
    with np.load(HERE / "fits/ring.npz") as saved:
        fit = {key: saved[key] for key in saved.files}
    times = pd.read_csv(HERE / "data/times.csv")
    order = np.argsort(fit["x_others"])
    return dict(
        offset=round(float(fit["offset"]), 4), ring=round(float(fit["ring_km"]), 2), mean=round(float(fit["mean_height"]), 3),
        y=numbers(fit["y"], 3), day=numbers(fit["day"], 3), sat=fit["sentinel6"].astype(int).tolist(),
        others=dict(x=numbers(fit["x_others"][order], 1), y=numbers(fit["y_others"][order], 1)),
        after=numbers(fit["mean_all"], 2), afterSd=numbers(fit["sd_all"], 2),
        times={form: [[n, float(f"{s:.3g}")] for n, s in zip(rows["readings"].tolist(), rows["seconds"])] for form, rows in times.groupby("form", sort=False)},
        land=land(),
    )  # fmt: skip


if __name__ == "__main__":
    data, source = figure_data(), (HERE / "start.js").read_text(encoding="utf-8")
    css = (HERE / "start.css").read_text(encoding="utf-8")
    extras = {key for needs in NEEDS.values() for key in needs}
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)

    def module(shown):
        return source.replace("__DATA__", json.dumps(shown, separators=(",", ":")))

    (folder / "start.mjs").write_text(module(data), encoding="utf-8")
    for name, title in TITLES.items():
        shown = {
            key: value
            for key, value in data.items()
            if key not in extras or key in NEEDS.get(name, [])
        }
        model = [
            ["figure", name.removesuffix("-map")],
            ["alt", title],
            ["solved", name == "ring-map"],
        ]
        script = module(shown).replace("export default", "const figures =")
        page = PAGE.format(
            title=title,
            css=css.replace(":host", ":root"),
            script=script,
            model=json.dumps(model),
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
