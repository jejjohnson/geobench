"""The figures of tutorial 29.1, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "ground": "What the plane saw",
    "sizes": "Seen and missed, by size",
    "account": "Three lines and a total",
    "overlap": "Count it once",
    "errors": "Which error moves the total?",
}


if __name__ == "__main__":
    f = fit("account")
    draw(
        "seen_missed_diffuse",
        "methane-seen-missed-diffuse",
        FIGURES,
        thin(f) | dict(map=f["map"], plants=f["plants"]),
    )
