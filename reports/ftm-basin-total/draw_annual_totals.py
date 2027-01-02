"""The figures of tutorial 29.2, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "six": "Six looks at one square",
    "days": "Day by day",
    "means": "How often is a survey too low?",
    "year": "From a snapshot to a year",
}


if __name__ == "__main__":
    f = fit("snapshots")
    draw("annual_totals", "methane-annual-totals", FIGURES, thin(f))
