"""The figures of a page of chapter 22: one module for the page, and one HTML file a
figure."""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from PIL import Image

from geobench.tutorials.digits import thin  # noqa: F401
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.append(str(REPORTS / "ftm-advanced-filters"))  # the figures of chapter 13

from figures import BORROWED, BROWSER, packed  # noqa: F401


def settings(script):
    """The settings of another script of the report."""
    return read_settings(HERE / f"{script}.py")


def fit(name):
    """The numbers of `fits/<name>.json`."""
    return json.loads((HERE / f"fits/{name}.json").read_text())


def jpeg(image, quality=82):
    """An image (row, column, colour), 0 to 1, as an address that a page can show."""
    file = io.BytesIO()
    whole = np.round(np.clip(image, 0, 1) * 255).astype("uint8")
    Image.fromarray(whole).save(file, "JPEG", quality=quality, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(file.getvalue()).decode()


def colours(light, bands=(2, 1, 0), low=200, high=99.5, top=None):
    """Three bands (row, column, 3) as a picture, 0 to 1. Each is stretched until
    its brightest pixels are white, unless `top` says where white is."""
    part = np.asarray(light, float)[list(bands)]
    top = np.percentile(part, high) if top is None else top
    return (np.clip((part - low) / (top - low), 0, 1) ** 0.7).transpose(1, 2, 0)


def shot(light, scale=1, **look):
    """A picture with its size in pixels."""
    rows, columns = light.shape[1:]
    return dict(src=jpeg(colours(light, **look)), rows=rows, columns=columns)


def rings(shapes, place):
    """Outlines that touch a piece of a field, in the piece's own pixels: for each the
    corners of its outer ring."""
    top, left, bottom, right = place
    frame = shapely.box(left, top, right, bottom)
    out = []
    for s in shapes:
        if not s.intersects(frame):
            continue
        for one in shapely.get_parts(s):
            at = shapely.get_coordinates(shapely.get_exterior_ring(one)) - [left, top]
            out.append(np.round(at, 1).tolist())
    return out


def draw(name, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which plumax's page loads, and a file for each
    figure; and the same for the page of the bench in the browser of the docs."""
    write_page(
        HERE,
        name,
        f"ftm_{name}.md",
        BROWSER / bench,
        figures,
        data,
        drawing=[
            REPORTS / "ftm-beer-lambert/light.js",
            REPORTS / "ftm-matched-filter/maps.js",
            REPORTS / "ftm-advanced-filters/kit.js",
            HERE / "sites.js",
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED,
    )


def example(field, box, half):
    """One of the finds that we looked at, in a picture of 2 `half` pixels."""
    corner = [
        int(np.clip((a + b) / 2 - half, 0, field.side - 2 * half))
        for a, b in (box[::2], box[1::2])
    ]
    top, left = corner
    return dict(
        shot=shot(field.light[:, top : top + 2 * half, left : left + 2 * half]),
        box=(np.array(box) - [*corner, *corner]).round(1).tolist(),
    )
