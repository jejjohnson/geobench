"""What the four `draw_*.py` share: colours, posterior densities, the CO₂ record, and writing one figure.

A figure with panels (`save`) is packed by `geobench.figures.interactive`, so `read_figure` reads it
back as numpy arrays. A small chart (`save_chart`) is drawn by its page's own script in `charts/`,
and its file holds the numbers as JSON.
"""

import html
import importlib.util
import json
from pathlib import Path

import numpy as np
from geobench.figures.interactive import colour_scale, write_figure
from scipy.ndimage import distance_transform_edt
from scipy.special import expit


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent


def saved_fits(report):
    """The `saved_fits.py` of another report: each has its own, under the same name."""
    spec = importlib.util.spec_from_file_location(
        f"saved_fits_{report}", REPORTS / report / "saved_fits.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit(name):
    with np.load(HERE / "fits" / f"{name}.npz") as stored:
        return {key: stored[key] for key in stored.files}


def heat(low, high, unit="°C"):
    return colour_scale("inferno", low, high, unit)


def rain(low, high, unit, extend="neither"):
    return colour_scale("YlGnBu", low, high, unit, extend)


def spread(high, unit, extend="max"):
    return colour_scale("Purples", 0, high, unit, extend)


def either_way(reach, unit, extend="both"):
    return colour_scale("RdBu_r", -reach, reach, unit, extend)


def past_border(values, inside, cells=3):
    """A map of the cells inside a border, carried a few cells past it so that the border cuts it."""
    full = np.full(inside.shape, np.nan)
    full[inside] = values
    away, nearest = distance_transform_edt(~inside, return_indices=True)
    return np.where(away <= cells, full[tuple(nearest)], np.nan)


def chance(mean, variance, nodes):
    """The logistic function averaged over a Gaussian, by Gauss-Hermite."""
    places, weights = np.polynomial.hermite_e.hermegauss(nodes)
    latent = mean[..., None] + np.sqrt(np.maximum(variance, 0))[..., None] * places
    return expit(latent) @ (weights / weights.sum())


def panel(title, *layers, line="", **more):
    return dict(title=title, line=line, layers=list(layers), **more)


def line(x, y, name, colour, width=1.8, dash=()):
    return dict(
        kind="line",
        x=np.asarray(x, float),
        y=np.asarray(y, float),
        name=name,
        pen=[colour, width, list(dash)],
    )


def band(x, low, high, name, colour):
    return dict(kind="band", x=x, low=low, high=high, name=name, colour=colour)


def points(x, y, name, colour, style="seen", **more):
    keep = np.isfinite(y)
    return dict(
        kind="points",
        x=x[keep],
        y=y[keep],
        name=name,
        style=style,
        colour=colour,
        **more,
    )


def density(draws, at, weights=None, logs=True):
    """A Gaussian kernel density at the places `at`, smoothed in log(draws) unless `logs` is False."""
    draws, at = np.asarray(draws, float), np.asarray(at, float)
    u, v = (np.log(draws), np.log(at)) if logs else (draws, at)
    if weights is None:
        weights, scale, effective = np.full(len(u), 1 / len(u)), u.std(), len(u)
    else:  # weighted draws count as many as their effective sample size, up to 3,000
        weights = weights / weights.sum()
        scale = np.sqrt(weights @ (u - weights @ u) ** 2)
        effective = min(1 / (weights**2).sum(), 3000)
    width = 1.06 * scale * effective**-0.2
    curve = (
        np.exp(-0.5 * ((v[:, None] - u) / width) ** 2)
        @ weights
        / (width * np.sqrt(2 * np.pi))
    )
    return curve / at if logs else curve


def rounded(values, digits=0):
    return [round(float(v), digits) for v in np.ravel(values)]


def co2_record():
    """Monthly CO₂ at Mauna Loa to February 2019: years, ppm, and how many months were learned from."""
    table = np.genfromtxt(
        HERE / "data/co2_monthly.csv", delimiter=",", skip_header=1, usecols=(1, 2)
    )[:732]
    return table[:, 0], table[:, 1], 545


def co2_figure(title, later, pen):
    year, ppm, n = co2_record()
    past = line(year[:n], ppm[:n], "training months", "f4", 1.6)
    ahead = line(year[n:], ppm[n:], later, "f1", pen)
    shade = [[float(year[n - 1] + year[n]) / 2, float(year[-1]), "hidden"]]
    shown = panel(title, past, ahead, unit="CO₂, ppm", digits=1, shade=shade)
    return dict(kind="series", columns=1, say="%", decimals=2, panels=[shown])


def _write(page, name, title, note, **parts):
    text = (HERE / "figure.html").read_text(encoding="utf-8")
    parts |= dict(
        title=html.escape(title, quote=False), note=html.escape(note, quote=False)
    )
    for key, value in parts.items():
        text = text.replace("{{" + key + "}}", value)
    path = HERE / "html" / page / f"{name}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save(page, name, title, figure, note=""):
    """One figure with panels, as `html/<page>/<name>.html`."""
    path = HERE / "html" / page / f"{name}.html"
    write_figure(
        path, title, note, **figure
    )  # packs the numbers, into GeoBench's own page
    data = path.read_text(encoding="utf-8").split('id="data">')[1].split("</script>")[0]
    script = (HERE / "viewer.js").read_text(encoding="utf-8")
    place = '<div class="gb" id="figure"></div>'
    _write(
        page,
        name,
        title,
        note,
        figure=place,
        script=script,
        type="application/octet-stream",
        data=data,
        width="64rem",
    )


def save_chart(page, name, title, numbers, note=""):
    """One small chart, as `html/<page>/<name>.html`, drawn by `charts/<page>.js`."""
    script = (HERE / f"charts/{page}.js").read_text(encoding="utf-8")
    place = f'<div class="ex-b"><svg id="{name}" role="img" aria-label="{html.escape(title)}"></svg></div>'
    data = json.dumps(numbers, separators=(",", ":"), allow_nan=False)
    _write(
        page,
        name,
        title,
        note,
        figure=place,
        script=script,
        type="application/json",
        data=data,
        width="34rem",
    )
