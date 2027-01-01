"""The figures of tutorial 24.4, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import HERE, draw, field, fit, gas
from field import CELLS
from fit_nobody import CONFIG

from geobench.tutorials.digits import thin
from geobench.tutorials.figures import pack
from geobench.tutorials.settings import read_settings


FIGURES = {
    "line": "When to send the detector back",
    "again": "The next plume narrows it down",
    "shrink": "How much ground is left",
    "search": "What a find is worth",
    "real": "Ten real places without a site",
}
PHOTOS = read_settings(HERE / "fetch_photos.py")["places"]


def photos(sources):
    """The pieces of Sentinel-2 as colours from 0 to 255, with what we know of each."""
    with np.load(HERE / "data/photos.npz") as f:
        light = f["pictures"].astype(float)
    low, high = np.quantile(light, [0.01, 0.99], axis=(1, 2, 3), keepdims=True)
    colours = np.clip((light - low) / (high - low), 0, 1) * 255
    about = []
    for p in PHOTOS:
        near = min(sources, key=lambda s: np.hypot(*(np.array(s["lonlat"]) - p["at"])))
        about.append(
            dict(see=p["see"]) | {k: near[k] for k in ("plumes", "days", "far", "rate")}
        )
    return dict(size=light.shape[1], values=pack(colours, "u1"), of=thin(about))


if __name__ == "__main__":
    f = fit("nobody")
    s, again = f["shown"], f["again"]
    draw(
        "nobody",
        "methane-no-site",
        FIGURES,
        dict(
            field=field(),
            lines=thin(f["lines"], 3),
            curve=thin(f["curve"]),
            area=thin(again["area"], 3),
            likely=thin(again["likely"], 3),
            held=thin(again["held"]),
            places=f["places"],
            detector=CONFIG["detector"],
            region=CONFIG["region"],
            first=3,  # the place inside our square
            photos=photos(f["real"]),
            shown=dict(
                place=np.round(s["place"]).tolist(),
                seen=[gas(v) for v in s["seen"]],
                told=[round(float(np.degrees(t[0])), 1) for t in s["told"]],
                film=[
                    dict(
                        nobody=round(m["nobody"], 4),
                        area=m["area"],
                        where=pack(
                            np.packbits(
                                np.array(list(m["where"]), int).reshape(
                                    2 * CELLS, 2 * CELLS
                                )[::-1]
                            ),
                            "u1",
                        ),
                    )
                    for m in s["film"]
                ],
            ),
        ),
    )
