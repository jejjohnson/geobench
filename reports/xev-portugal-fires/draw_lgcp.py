"""The figures of tutorial 21.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-portugal-fires/dvc.yaml:draw_lgcp
"""

import json

import numpy as np
from cox import CONFIG as COX, triangles
from fires import CONFIG as SHARED, HERE, Land
from fit_lgcp import CONFIG as FIT
from fit_lgcp_reach import CONFIG as REACH
from maps import Country, dots, show

from geobench.tutorials.figures import pack, rounded


FIGURES = {
    "surprise": "A smooth surprise, drawn from the prior",
    "mesh": "The mesh under the field",
    "field": "The land, the surprise, and both",
    "chance": "Where the rate is high for sure",
    "slopes": "The slopes with and without the field",
    "reach": "The range of the field on finer meshes",
    "scores": "Hidden fires and hidden squares",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/lgcp.json").read_text())
    chain = json.loads((HERE / "fits/lgcp_nuts.json").read_text())
    reach = json.loads((HERE / "fits/lgcp_reach.json").read_text())
    own = json.loads((HERE / "fits/lgcp_own.json").read_text())
    maps = np.load(HERE / "fits/lgcp.npz")
    land = Land()
    place = Country(land)
    fires = land.fires[land.fires.year == FIT["year"]]
    corners, faces = triangles(land, COX["edge"])
    edges = np.unique(
        np.sort(
            np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]]),
            axis=1,
        ),
        axis=0,
    )
    # the edge of the mesh, which summer, and the range: mean and 95 % range   [km]
    ladder = lambda rows: [
        [r["edge"], r.get("one", 0), *rounded(np.delete(r["dials"]["reach"], 1), 1)]
        for r in rows
    ]
    layer = lambda v: pack(place.mean(v), "i2", scale=1000)
    show(
        "lgcp",
        "xev_lgcp.md",
        "portugal-fire-field",
        FIGURES,
        dict(
            country=place.data(),
            fires=dots(fires[["x", "y"]]),
            year=str(FIT["year"]),
            mean=layer(maps["mean"]),
            sd=layer(maps["sd"]),
            field=layer(maps["field"]),
            ground=layer(maps["mean"] - maps["field"]),
            corners=dots(corners),
            edges=pack(edges, "u2"),
            n=fit["fires"],
            area=float(land.area.sum()),
            dials=fit["dials"],
            names=fit["names"],
            slopes={k: rounded(v, 4) for k, v in fit["slopes"].items()},
            alone=fit["alone"],
            chain=chain[f"{COX['edge']}"]["slopes"],
            reach=dict(
                truth=REACH["made"]["reach"],
                fires=ladder(reach["fires"]),
                places=ladder(reach["places"]),
                own=ladder(own["fires"]),
                half=ladder(reach["half"]),
                gain={f"{r['edge']:g}": round(r["gain"], 3) for r in reach["half"]},
                made=ladder(reach["made"]),
                crowded=ladder(reach["made with own"]),
                crowded_own=ladder(own["made"]),
            ),
            scores=fit["scores"],
            widths=[f"{km:g}" for km in FIT["widths"]],
            past=[f"{km:g}" for km in FIT["past"]],
            sure=FIT["sure"],
            middle=SHARED["prior"]["middle"],
        ),
    )
