"""The figures of tutorial 27.3, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin


FIGURES = {
    "again": "On now, on again later?",
    "worth": "What twenty looks are worth",
    "plans": "Three ways to spend twenty looks",
    "holds": "Does the range hold the truth?",
}


if __name__ == "__main__":
    f = fit("switch")
    for plan in f["plans"].values():
        for way in ("counted", "switch"):
            del plan[way]["middle"]
    draw("on_and_off", "methane-on-and-off", FIGURES, thin(f, 4))
