"""The figures of tutorial 4.2, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import HERE, draw, fit, reading
from fit_film import BOX, CONFIG as FILM, EAST, NORTH
from puffs import CONFIG as SHARED

from geobench.tutorials.digits import thin


FIGURES = {
    "film": "Three pictures in half a minute",
    "wind": "The wind of the ten minutes before",
    "follow": "Puffs in a wind that turns",
    "metre": "Gas per metre: seen, and said by the puffs",
    "history": "One picture, read as a history",
    "turns": "Where is the gas beside the straight plume?",
}


if __name__ == "__main__":
    f, turns = fit("film"), fit("turns")
    with np.load(HERE / "data/film.npz") as file:
        gas = file["gas"]
        when, high, low = file["when"], file["high"], file["low"]
    window = FILM["shown"]
    r0, r1 = np.searchsorted(NORTH, window["north"])
    c0, c1 = np.searchsorted(EAST, window["east"])
    # north to the right, and west on top
    turned = np.nan_to_num(gas[:, r0:r1, c0:c1]).transpose(0, 2, 1)
    good = np.isfinite(high)
    tell = lambda row: {k: row[k] for k in ("says", "read", "reach", "far", "age")}
    draw(
        "film",
        "methane-film",
        FIGURES,
        dict(
            station=SHARED["station"],
            maps={f"g{k}": reading(g) for k, g in enumerate(turned)},
            clocks=FILM["clocks"],
            full=FILM["full"],
            size=BOX["size"],
            south=float(NORTH[r0]),
            west=float(EAST[c0]),
            rows=turned.shape[1],
            columns=turned.shape[2],
            now=f["now"],
            wind=dict(
                when=when[good].tolist(),
                high=thin(high[good]),
                low=thin(np.where(np.isfinite(low[good]), low[good], None)),
            ),
            bins=f["bins"],
            rate=FILM["rate"],
            seen=thin([frame["line_bins"] for frame in f["frames"]]),
            winds={
                k: thin({n: v[n] for n in ("factor", "miss", "flat", "alike")})
                | dict(rows=[thin(tell(r)) for r in v["rows"]])
                for k, v in f["winds"].items()
                if k in window["winds"]
            },
            turns=thin(turns["at"]),
            hours={
                k: thin({n: v[n] for n in ("speed", "way")}) for k, v in turns["episodes"].items()
            },
        ),
    )
