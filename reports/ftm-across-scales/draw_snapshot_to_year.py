"""The figures of tutorial 30.6, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "week": "A week by the minute",
    "few": "A few leaks hold the gas",
    "stretches": "How a mean gets calm",
    "looks": "A number of looks",
    "sites": "One picture of many sites",
    "year": "A year of passes",
}


if __name__ == "__main__":
    draw(
        "snapshot_to_year",
        "methane-snapshot-to-year",
        FIGURES,
        thin(fit("year")) | dict(overpass=fit("year")["pass_at"]),
    )
