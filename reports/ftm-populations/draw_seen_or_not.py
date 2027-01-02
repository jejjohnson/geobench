"""The figures of tutorial 28.1, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin


FIGURES = {
    "story": "An hour in the air",
    "behind": "The leak behind a reading",
    "sizes": "What we read, and what flew by",
    "parts": "One fault after the other",
    "windy": "From calm days to windy ones",
}


if __name__ == "__main__":
    draw("seen_or_not", "methane-seen-or-not", FIGURES, thin(fit("thinned"), 4))
