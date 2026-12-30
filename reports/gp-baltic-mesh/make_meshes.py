"""The coast and the triangles, once: DVC keeps `data/meshes.npz` and `data/land.json`.

    PYTHONPATH=src uv run --with numpy,scipy,shapely,pyproj,triangle,matplotlib,pyyaml python reports/gp-baltic-mesh/make_meshes.py

The coast is Natural Earth's at 1:10 million. All places are in km on a flat map of equal area around 59.5° N, 19.5° E.
The sea is widened by a few km before the corners of its coast are taken off, so that the narrow straits stay open. The
mesh ends in the North Sea, 300 km west of the last cast that we use. The generator is Triangle, with angles of at least 28°.

- `meshes.npz`: `v_<name>` (nodes, 2) and `t_<name>` (triangles, 3) for the sea with edges of at most 40, 20, 12 and 6 km,
  for a box without any land (`box`), for squares without a coast around the patch of `explain.py` (`patch_<edge>_<extra>_<shift>`,
  the extra water in ranges) and for one square of 900 km (`square`); `x`, `y`: the casts of `casts.npz` that we use, and `rows`: which ones they are.
- `land.json`: the outlines of the land for the figures.
"""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pyproj
import shapely
import triangle
from matplotlib.tri import Triangulation
from shapely.geometry import Polygon, box, shape
from shapely.ops import transform, unary_union

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
COAST = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_land.geojson"
# degrees: the Baltic with the Kattegat, the open water to its west, and the inner waters of Jutland, which are left out
BALTIC = Polygon([(9.0, 56.9), (8.8, 58.5), (10.5, 59.0), (11.6, 59.0), (12.5, 58.5), (17, 60.5), (16, 63), (20.5, 66.5), (26.5, 66.5),
                  (27, 64), (24, 62), (31, 61.2), (31, 59), (25, 56), (19.5, 52.8), (9, 53)])  # fmt: skip
WEST = box(4.5, 57.1, 9.2, 59.2)
FJORD = Polygon([(8.9, 56.3), (10.28, 56.3), (10.28, 57.09), (9.95, 57.1), (8.9, 57.1)])
# edge: how far the sea is widened, how much its coast is smoothed (km), the smallest island that is kept (km²)
SEAS = CONFIG["seas"]
PATCH_MIDDLE, PATCH_HALF = (
    CONFIG["patch_middle"],
    CONFIG["patch_half"],
)  # a square south of Gotland, the same as PATCH in explain.py
PATCH_EDGES, PATCH_RANGE, SHIFTS = (
    CONFIG["patch_edges"],
    CONFIG["patch_range"],
    CONFIG["shifts"],
)
SHOWN = box(-740, -690, 640, 800)

flat = pyproj.Proj(proj="laea", lat_0=59.5, lon_0=19.5, units="km")


def on_the_map(area):
    return transform(flat, shapely.segmentize(area, 0.1))


def coast(sea, widen, smooth, island):
    """The largest piece of the widened sea, with a simpler outline and without the small islands."""
    wide = (
        sea.buffer(widen, join_style="mitre")
        .buffer(-widen / 2, join_style="mitre")
        .simplify(smooth)
    )
    wide = wide.buffer(-1.2).buffer(1.2).simplify(0.6 * smooth)
    wide = (
        max(wide.geoms, key=lambda part: part.area)
        if wide.geom_type == "MultiPolygon"
        else wide
    )
    return Polygon(
        wide.exterior, [ring for ring in wide.interiors if Polygon(ring).area > island]
    )


def mesh(area, edge):
    """Triangles of at most the area of an equilateral one with this edge, and the nodes that they use."""
    points, lines = [], []
    for ring in (area.exterior, *area.interiors):
        corners = np.array(shapely.segmentize(ring, edge).coords)[:-1]
        first, n = len(points), len(corners)
        points += corners.tolist()
        lines += [[first + i, first + (i + 1) % n] for i in range(n)]
    plan = dict(vertices=np.array(points), segments=np.array(lines))
    if area.interiors:
        plan["holes"] = np.array(
            [Polygon(ring).representative_point().coords[0] for ring in area.interiors]
        )
    made = triangle.triangulate(plan, f"pq28a{np.sqrt(3) / 4 * edge**2:.3f}")
    used, corners = np.unique(made["triangles"], return_inverse=True)
    return made["vertices"][used], corners.reshape(-1, 3).astype(np.int32)


if __name__ == "__main__":
    with urllib.request.urlopen(COAST) as answer:
        parts = [
            shapely.make_valid(shape(one["geometry"]))
            for one in json.load(answer)["features"]
        ]
    land = on_the_map(
        unary_union([part.intersection(box(2, 50, 36, 71)) for part in parts])
    ).buffer(0)
    sea = (
        on_the_map(unary_union([BALTIC, WEST]))
        .difference(land)
        .difference(on_the_map(FJORD))
    )
    meshes = {str(edge): mesh(coast(sea, *how), edge) for edge, how in SEAS.items()}

    casts = np.load(HERE / "data/casts.npz")
    lon, lat = casts["lon"], casts["lat"]
    xy = np.stack(flat(lon, lat), 1)
    nodes, corners = meshes["20"]
    inside = Triangulation(*nodes.T, corners).get_trifinder()(*xy.T) >= 0
    ours = (
        (lon > 9.6) & ((lat < 58) | (lon > 13)) & ~((lon < 15) & (lat > 60))
    )  # not the Skagerrak, nor the lakes
    rows = np.flatnonzero(inside & ours)
    print(
        f"{ours.sum()} casts in the box of the Baltic, {len(rows)} of them inside the mesh"
    )

    low, high = xy[rows].min(0), xy[rows].max(0)
    meshes["box"] = mesh(box(*(low - 300), *(high + 300)), 20)
    middle = np.array(PATCH_MIDDLE)
    for edge in PATCH_EDGES:
        rng = np.random.default_rng(CONFIG["seed"])
        for shift in range(SHIFTS.get(edge, 6)):
            off = rng.uniform(0, edge, 2)
            out = PATCH_HALF + PATCH_RANGE
            meshes[f"patch_{edge}_1_{shift}"] = mesh(
                box(*(middle - out - off), *(middle + out + edge - off)), edge
            )
    for extra in (0, 0.25, 0.5):
        out = PATCH_HALF + extra * PATCH_RANGE + 1
        meshes[f"patch_30_{extra:g}_0"] = mesh(
            box(*(middle - out), *(middle + out)), 30
        )
    meshes["square"] = mesh(box(0, 0, 900, 900), 20)

    held = {}
    for name, (nodes, corners) in meshes.items():
        held |= {f"v_{name}": nodes.round(4), f"t_{name}": corners}
        if "patch" not in name:
            sides = np.linalg.norm(
                nodes[corners] - nodes[np.roll(corners, 1, 1)], axis=2
            )
            print(
                name,
                len(nodes),
                "nodes",
                len(corners),
                "triangles, edges (1, 50, 99 %)",
                np.percentile(sides, (1, 50, 99)).round(1),
            )
    np.savez_compressed(
        HERE / "data/meshes.npz",
        x=xy[rows, 0].round(4),
        y=xy[rows, 1].round(4),
        rows=rows,
        **held,
    )
    outline = land.intersection(SHOWN).simplify(1.8).buffer(0)
    rings = [
        np.round(np.array(part.exterior.coords)).astype(int).ravel().tolist()
        for part in outline.geoms
        if part.area > 50
    ]
    (HERE / "data/land.json").write_text(
        json.dumps(rings, separators=(",", ":")), encoding="utf-8"
    )
