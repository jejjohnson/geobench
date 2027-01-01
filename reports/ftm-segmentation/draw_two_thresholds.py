"""The figures of tutorial 17.3, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, leak, thin, way


FIGURES = {
    "grow": "A high line finds, a low line draws",
    "flood": "The largest puddle in plain noise",
    "lows": "How low may the low line go?",
    "worth": "One line or two",
}


if __name__ == "__main__":
    f, one = fit("two_thresholds"), fit("one_threshold")
    best = next(r for r in f["rows"] if r["low"] == 0.6)
    mean = lambda v: sum(v) / len(v)
    draw(
        "two_thresholds",
        "methane-two-thresholds",
        FIGURES,
        dict(
            leaks=leak("split"),
            flood=thin(f["flood"], 3),
            lows=[dict(low=r["low"], high=thin(r["high"], 3), half=thin(r["test"]["half"], 3), overlap=thin(mean(r["test"]["all"]), 3),
                       over=thin(r["over"][3], 3), mass=thin(r["test"]["mass"][3], 3)) for r in f["rows"]],
            worth=[way("one line at 1.4", "f4", one["ways"]["promise"]), way("two lines, 0.6 and 1.7", "f1", best["test"])],
        ),
    )  # fmt: skip
