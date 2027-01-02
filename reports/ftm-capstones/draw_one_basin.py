"""The figures of tutorial 35.3, from the saved numbers. Nothing is computed here."""

import numpy as np
from figuring import draw, fit, thin


FIGURES = {
    "square": "One square of 40 km",
    "readings": "Ten readings of the same square",
    "believe": "Whom do you believe?",
    "links": "What makes the bar long?",
    "hidden": "Foretold by the others",
    "exam": "96 made squares",
}


def shown():
    d = fit("basin")
    place, satellite = d["place"], next(r for r in d["rows"] if "map" in r)

    def moved(xy, digits):
        """Places in km from the south-west corner."""
        return np.round(np.array(xy) - d["corner"], digits).tolist()

    leaks = np.array(place["leaks"])
    keep = ("name", "parts", "value", "chance", "alike")
    return dict(
        sites=moved(place["sites"], 2),
        stations=moved(place["stations"], 2),
        leaks=[
            [*xy, round(rate)]
            for xy, rate in zip(moved(leaks[:, :2], 2), leaks[:, 2], strict=True)
        ],
        squares=[
            [*xy, v]
            for xy, v in zip(
                moved(satellite["squares"], 2), thin(satellite["map"], 3), strict=True
            )
        ],
        rows=[
            thin({k: r[k] for k in keep}, 4)
            | dict(
                own=d["own"][r["maker"]],
                # how much of a season's own factor is left in the reading
                season=round(float(np.linalg.norm(list(r["quarters"].values()))), 3),
            )
            for r in d["rows"]
        ],
        answer=thin(d["answer"], 2),
        word=thin(d["word"], 2),
        sets=thin(d["sets"], 2),
        makers=d["makers"],
        off=thin(d["off"], 2),
        links=thin(d["links"], 3),
        plans=thin(d["plans"], 3),
        hidden=thin(d["hidden"], 4),
        worlds=thin(d["exam"]["rows"], 2),
        holds=thin(
            {k: d["exam"][k]["holds"] for k in ("all", "points", "wide", "bare")}, 3
        ),
    )


if __name__ == "__main__":
    draw("one_basin", "methane-one-basin", FIGURES, shown())
