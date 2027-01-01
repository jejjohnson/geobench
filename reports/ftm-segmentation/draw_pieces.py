"""The figures of tutorial 17.4, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, numbered, packed, thin, way


FIGURES = {
    "label": "From pixels to pieces",
    "trade": "The smallest piece sets the line",
    "gap": "Join what is near",
    "worth": "Small or large, found and drawn",
}


if __name__ == "__main__":
    f, shown = fit("pieces"), fit("shown")["field"]["3"]
    rows = lambda source, joint: [r for r in f["areas"] if (r["source"], r["joint"]) == (source, joint)]
    of = lambda source, joint, least: next(r for r in rows(source, joint) if r["least"] == least)
    draw(
        "pieces",
        "methane-pieces",
        FIGURES,
        dict(
            field=dict(map=packed(shown["map"], 20), truth=numbered(shown["truth"])),
            trade={s: [thin({k: r[k] for k in ("least", "line", "half")}, 3) for r in rows(s, 8)] for s in ("raw", "calm")},
            gap=thin([dict(gap=r["gap"], pieces=r["pieces"], two=r["two"]) for r in f["merge"]], 3),
            worth=[
                way("blurred, at least 5 pixels", "f4", of("calm", 8, 5)),
                way("blurred, at least 50", "f3", of("calm", 8, 50)),
                way("not blurred, at least 50, 4 neighbours", "f1", of("raw", 4, 50)),
            ],
        ),
    )  # fmt: skip
