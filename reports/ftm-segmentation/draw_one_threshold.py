"""The figures of tutorial 17.2, from the saved numbers. Nothing is computed here."""

from drawing import bits, draw, fit, numbered, packed, thin, way


FIGURES = {
    "field": "Drag the line",
    "bars": "Where each rule puts the line",
    "squares": "Otsu in a square around a plume",
    "best": "Find with a high line, draw with a low one",
    "worth": "Five rules, found and drawn",
}
NAMES = {
    "promise": "ten false pieces",
    "fixed": "three times the noise",
    "top 1 %": "the top 1 %",
    "otsu": "Otsu",
}


if __name__ == "__main__":
    f, shown = fit("one_threshold"), fit("shown")["field"]
    colours = ["f4", "f3", "f2", "f1"]
    draw(
        "one_threshold",
        "methane-one-threshold",
        FIGURES,
        dict(
            field={k: dict(map=packed(shown[k]["map"], 20), truth=numbered(shown[k]["truth"])) for k in ("2", "3", "5")},
            lines=[dict(words=NAMES[n], line=thin(f["ways"][n]["line"], 3), empty=f["ways"][n]["empty"]) for n in NAMES],
            bars=f["bars"],
            squares=thin(f["squares"], 3),
            best=thin({k: f["lines"][k] for k in ("coarse", "overlap")} | dict(false=f["lines"]["false"][::4]), 3),
            worth=[way(NAMES[n], c, f["ways"][n]) for n, c in zip(NAMES, colours, strict=True)],
        ),
    )  # fmt: skip
