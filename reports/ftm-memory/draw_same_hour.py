"""The figures of tutorial 27.1, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin


FIGURES = {
    "clock": "A perfect satellite that comes at one hour",
    "air": "The same leak at every hour",
    "strong": "Only the leaks above a limit",
    "pairs": "One pass a day, and two unknowns",
    "season": "Landfills through the year",
}


if __name__ == "__main__":
    f = fit("hour")
    draw("same_hour", "methane-same-hour", FIGURES, thin(f, 4))
