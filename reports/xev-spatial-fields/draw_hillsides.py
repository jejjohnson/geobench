"""The figures of tutorial 13.7, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-spatial-fields/dvc.yaml:draw_hillsides
"""

import json

import numpy as np
from fields import HERE, said
from fit_hillsides import CONFIG as FIT
from hillside import CONFIG as HILLS, network as gauges
from sheets import network, short
from show import show

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CUT = read_settings(HERE / "fetch_hillsides.py")["cut"]["longitude"]
FIGURES = {
    "section": "How wide is a hillside?",
    "leftovers": "Turn the wind",
    "winds": "The wind that the rain gauges imply, and the real one",
    "widths": "Which width of a hillside matters?",
    "gains": "Gauges that the map hasn't seen",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/hillsides.json").read_text())
    wide = json.loads((HERE / "fits/hillside_widths.json").read_text())
    maps, land = np.load(HERE / "fits/hillsides.npz"), np.load(HERE / "hillsides/rises.npz")
    net, _ = gauges()
    middle, sure = (v[:, 0] for v in said(net.votes))
    # a record with a loose vote has no middle of its own to speak of
    where, some = net.where, (np.isfinite(net.y).sum(1) >= CONFIG["least"]) & (sure < CONFIG["loose"])
    near = np.flatnonzero((np.abs(where.lon - CUT) < CONFIG["close"]) & (where.lat > land["cut_latitude"][0]) & (where.lat < land["cut_latitude"][-1]) & (sure < CONFIG["loose"]))
    slope = np.array(fit["models"]["lift"]["slope"])
    percent = lambda v: np.round(100 * np.expm1(v)).astype(int).tolist()
    show(
        "hillsides",
        "xev_hillsides.md",
        "iberia-hillsides",
        FIGURES,
        network()
        | dict(
            ask=CONFIG["ask"],
            every=CONFIG["every"],
            width=FIT["width"],
            unit=HILLS["rise"],
            cut=dict(
                longitude=CUT,
                latitude=[float(land["cut_latitude"][0]), float(land["cut_latitude"][-1])],
                height=pack(land["cut_height"], scale=1),
                widths=land["widths"].tolist(),
                smooth=[pack(v, scale=1) for v in land["cut_smooth"]],
                rise=[pack(v, scale=10) for v in land["cut_rise"]],
                gauges=[[short(where.name.iloc[i]), round(float(where.lat.iloc[i]), 3), round(float(where.altitude.iloc[i])), round(float(np.exp(middle[i])), 1), int(np.isfinite(net.y[i]).sum())] for i in near],
            ),
            regions=CONFIG["regions"],
            # what the map of 13.4 leaves over at gauges, when their block of land is hidden
            left=[
                [short(n), round(float(a), 3), round(float(b), 3), *rounded(r * HILLS["rise"], 1), round(float(100 * np.expm1(m - g)), 1)]
                for n, a, b, r, m, g in zip(where.name[some], where.lat[some], where.lon[some], maps["gauge_rise"][some], middle[some], maps["land_blocks"][some], strict=True)
            ],
            winds=dict(rain=rounded(maps["wind_cells"], 3), real=rounded(maps["real_cells"], 1)),
            firm=rounded(maps["firm_cells"], 2),
            adds=dict(rain=[percent(v) for v in maps["own_cells_adds"]], real=[percent([v * slope[0], *sorted(v * slope[1:])]) for v in maps["lift_cells"]]),
            lift=rounded(maps["lift_cells"], 2),
            widths={k: rounded(np.array(v) - wide["land"][0], 1) for k, v in wide.items() if k not in ("widths", "land", "few")} | dict(at=wide["widths"]),
            gains={k: {t: rounded(v[t]["gain"], 1) for t in ("gauges", "blocks")} for k, v in fit["models"].items() if k != "land"},
        ),
    )
