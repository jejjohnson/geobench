"""The figures of tutorial 12.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-stations/dvc.yaml:draw_one_by_one
"""

import json

import pandas as pd
from network import CONFIG as NETWORK, HERE, stations
from sheets import draw, exact, network

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "record": "110 stations, and one record",
    "maps": "The map of each number",
    "which": "Which map is real?",
    "halves": "The same station, twice",
    "pair": "Two stations",
}


def every_month(where, years):
    """The wettest day of each month in tenths of a mm, by station, year and month, and −999 where a year is not whole."""
    months = pd.read_csv(HERE / "data/months.csv", index_col=["station_id", "year"])
    whole = pd.MultiIndex.from_product([where.index, years])
    return pack(months.reindex(whole).to_numpy().ravel(), scale=10, missing=-999)


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/one_by_one.json").read_text())
    where, years, _ = stations()
    worlds = fit["worlds"]
    draw(
        "one_by_one",
        "xev_one_by_one.md",
        "iberia-one-by-one",
        FIGURES,
        network()
        | dict(
            start=CONFIG["start"],
            pair=CONFIG["pair"],
            place=CONFIG["place"],
            period=NETWORK["period"],
            periods=NETWORK["periods"],
            months=every_month(where, years),
            ranges={
                k: rounded(v, 2 if k in ("location", "level") else 3)
                for k, v in fit["ranges"].items()
            },
            curves=exact(fit["curves"], fit["ranges"]["level"]),
            halves={k: rounded(v, 3) for k, v in fit["halves"].items()},
            alike=fit["alike"],
            worlds=dict(
                same=worlds["same"],
                real=rounded(worlds["real"], 3),
                fake=rounded(worlds["fake"], 3),
            ),
        ),
    )
