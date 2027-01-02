"""The figures of tutorial 31.1, from the saved numbers. Nothing is computed here."""

from geobench.tutorials.digits import thin

from drawing import draw, fit


FIGURES = {
    "tub": "One tap and one drain",
    "taps": "What came in and what went out",
    "forecast": "Learn until 1997, and say the rest",
    "backtest": "The same from every year",
    "puff": "What is left of a puff",
    "stop": "From 1750, and the day that people stop",
}


if __name__ == "__main__":
    f = fit("one_box")
    draw("one_box", "methane-one-box", FIGURES, thin(f, 5))
