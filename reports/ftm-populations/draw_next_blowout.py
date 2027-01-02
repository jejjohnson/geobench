"""The figures of tutorial 28.4, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin


FIGURES = {
    "level": "Once in so many hours",
    "shapes": "Where does the tail start?",
    "carried": "One campaign foretells the next",
    "again": "Look again some minutes later",
    "record": "Behind the largest number",
}


if __name__ == "__main__":
    draw("next_blowout", "methane-next-blowout", FIGURES, thin(fit("blowout"), 4))
