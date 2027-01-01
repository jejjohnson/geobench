"""The figures of tutorial 14.1, from the saved numbers."""

import numpy as np
from figures import draw, fit, gas_map, grid, picture

from geobench.tutorials.digits import thin
from geobench.tutorials.figures import pack
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WAYS = ("neighbours", "bands", "simulated", "learned")
FIGURES = {
    "hidden": "A plume that the eye can't see",
    "spectrum": "One pixel, and four guesses of its light without the gas",
    "maps": "The gas that each background gives back",
    "scores": "How far off, how much false gas, and how much of the plume",
    "places": "The same leak in forty places",
}


if __name__ == "__main__":
    f, m = fit("four"), grid("four")
    top, bottom, left, right = CONFIG["window"]
    cut = lambda a: a[top:bottom, left:right]
    nm = np.array(f["nm"])
    band = int(np.argmin(np.abs(nm - CONFIG["band"])))
    good, gas = cut(m["good"]), cut(m["gas"])
    seen, truth = cut(m["seen"]), cut(m["truth"])
    # pixels along the middle of the plume and one beside it, for the spectra
    rows = np.array([np.unravel_index(np.argmin(np.where(good, np.abs(gas - v), np.inf)), gas.shape) for v in CONFIG["looks"]])
    percent = lambda a: 100 * np.expm1(a - truth[tuple(rows.T)])
    draw(
        "four_backgrounds",
        "methane-four-backgrounds",
        FIGURES,
        dict(
            size=[right - left, bottom - top],
            rgb=picture(cut(m["rgb"])),
            band=float(nm[band]),
            # ln light of one band, in thousandths from its middle
            clean=pack(np.where(good, truth[..., band] - np.nanmedian(truth[..., band][good]), np.nan), "i2", scale=1000, missing=-32768),
            dark=pack(np.where(good, seen[..., band] - truth[..., band], np.nan), "i2", scale=10000, missing=-32768),
            gas=gas_map(np.where(good, gas, np.nan)),
            maps={n: gas_map(cut(m[f"map_{n}"])) for n in WAYS},
            nm=thin(nm),
            looks=[
                dict(
                    at=int(r * (right - left) + c),
                    gas=float(gas[r, c]),
                    light=thin(np.exp(truth[r, c])),
                    seen=thin(percent(seen[tuple(rows.T)])[i], 3),
                    guess={n: thin(percent(cut(m[f"guess_{n}"])[tuple(rows.T)])[i], 3) for n in WAYS},
                )
                for i, (r, c) in enumerate(rows)
            ],
            ways={n: thin({k: f["ways"][n][k] for k in ("miss", "false", "false_middle", "here")}) for n in WAYS},
            places=thin(f["places"], 3),
            noise=float(np.sqrt(np.mean(np.square(f["noise"])))),
            known=f["known_ground"],
            leak=read_settings(__file__.replace("draw_four_backgrounds", "fit_four"))["leak"],
        ),
    )
