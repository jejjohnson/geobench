"""The figures of tutorial 21.4, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "slope": "A slope out of a crowd",
    "crowd": "Fifty guesses walk to the answer",
    "members": "How many guesses does it need?",
    "station": "Smooth guesses or torn guesses",
    "numbers": "How many numbers can a crowd listen to?",
}


if __name__ == "__main__":
    f = fit("no_slopes")
    draw(
        "no_slopes",
        "methane-no-slopes",
        FIGURES,
        thin({k: f[k] for k in f if k != "torn"}, 4) | dict(torn=thin(f["torn"], 3)),
    )
