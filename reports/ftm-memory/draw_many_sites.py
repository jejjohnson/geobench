"""The figures of tutorial 27.8, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin


FIGURES = {
    "borrow": "Your site, and what it borrows",
    "sizes": "How large is it, really?",
    "later": "Seven more days of flights",
    "top": "The twenty worst",
}


if __name__ == "__main__":
    f = fit("many")
    draw("many_sites", "methane-many-sites", FIGURES, thin(f, 4))
