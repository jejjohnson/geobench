"""Tutorial 18.10, vet a whole scene: every candidate of the desert with all of its
tests, and plumax's operator on a piece of it."""

import json
import time

import numpy as np
from affine import Affine
from candidates import HERE, TEST, Wide, jax, misfit, save
from fit_wind import long_axis, off_axis
from geoarray import GeoArray
from plumax.geo import PlumeVetting

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def one_call(seen, masks, taken):
    """`PlumeVetting` on a piece of the scene, against our own fast version."""
    wide = seen.wide
    r0, r1, c0, c1 = CONFIG["piece"]
    box = slice(r0, r1), slice(c0, c1)
    inside = [m for m in masks if m[box].sum() == m.sum()][: CONFIG["asked"]]
    place = Affine(wide.scene.size, 0, 0, 0, -wide.scene.size, 0)
    about = dict(crs="EPSG:32637")
    cube = GeoArray(
        np.moveaxis(wide.light[box], -1, 0),
        place,
        dims=("band", "y", "x"),
        attrs={"wavelengths": wide.nm},
        **about,
    )
    map_ = GeoArray(seen.reading[box], place, dims=("y", "x"), **about)
    op = PlumeVetting(
        window=wide.window,
        table=wide.table,
        delta_grid=wide.grid,
        n_null=CONFIG["copies"],
        key=jax.random.key(CONFIG["seed"]),
        k=TEST["k"],
        keep=TEST["keep"],
        degree=TEST["degree"],
        box=TEST["box"],
    )
    start = time.perf_counter()
    scores = op(cube, map_, np.stack([m[box] for m in inside]))
    print(f"one call: {time.perf_counter() - start:.1f} s")
    # The operator only knows the candidates that it is given: so does ours here
    known = np.any(inside, axis=0)
    ours = [misfit(seen.quick(m, known)) for m in inside]
    return dict(
        copies=CONFIG["copies"],
        at=[np.argwhere(m).mean(0).tolist() for m in inside],
        d_norm=scores["d_norm"].values.tolist(),
        p=scores["p_null"].values.tolist(),
        gas=scores["delta_x_mol_m2"].values.tolist(),
        ours=ours,
    )


if __name__ == "__main__":
    wide = Wide("desert")
    seen = wide.seen()
    line = seen.line()
    found = seen.found(line)
    taken = seen.taken(found)
    wind = json.loads((HERE / "fits/wind.json").read_text())
    null = json.loads((HERE / "fits/null_desert.json").read_text())["table"]
    plain = [r for r in null if r["rate"] == 0]
    rows = []
    for mask in found:
        at = np.argwhere(mask).mean(0)
        row = plain[
            int(np.argmin([np.hypot(*np.subtract(r["at"], at)) for r in plain]))
        ]
        assert row["pixels"] == mask.sum()
        weight = np.maximum(seen.z[mask], 0.01)
        axis = long_axis(mask, weight, np.array(wind["axes"]))
        off = off_axis(axis, wind["desert"]["to"])
        rows.append(
            dict(
                at=at.round(1).tolist(),
                kind=row["kind"],
                name=row["name"],
                pixels=int(mask.sum()),
                top=float(seen.z[mask].max()),
                misfit=row["misfit"],
                p=row["p"],
                chosen=row["chosen"],
                off=off,
            )
        )
    tests = {
        "misfit under 0.3": lambda r: r["misfit"] < CONFIG["cut"],
        "p of random places": lambda r: r["p"] <= CONFIG["level"],
        "p of chosen places": lambda r: r["chosen"] <= CONFIG["level"],
        "along the wind": lambda r: r["off"] <= CONFIG["half"],
        "p of chosen places, and along the wind": lambda r: (
            r["chosen"] <= CONFIG["level"] and r["off"] <= CONFIG["half"]
        ),
    }
    counts = {
        w: {
            k: [
                sum(t(r) for r in rows if r["kind"] == k),
                sum(r["kind"] == k for r in rows),
            ]
            for k in ("known", "false")
        }
        for w, t in tests.items()
    }
    save(
        "whole",
        dict(
            rows=rows,
            counts=counts,
            map=seen.z[:: CONFIG["thin"], :: CONFIG["thin"]].round(1).tolist(),
            thin=CONFIG["thin"],
            operator=one_call(seen, found, taken),
            line=line,
        ),
    )
    print(counts)
    for r in rows:
        print(r)
