"""The figures of tutorial 31.3, from the saved numbers. Nothing is computed here."""

from geobench.tutorials.digits import thin

from drawing import draw, fit


FIGURES = {
    "mix": "Mix your own air",
    "air": "The level and its carbon",
    "taps": "Microbes and fossil gas",
    "doubts": "What we do not know",
    "wait": "Thirty Tg more",
    "turn": "If the taps had stayed",
}


if __name__ == "__main__":
    f = fit("isotopes")
    draw("isotopes", "methane-isotopes", FIGURES, thin(f, 5))
