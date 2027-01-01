"""The figures of tutorial 17.12, from the saved numbers. Nothing is computed here."""

from drawing import bits, draw, fit, packed, thin, variation, way


FIGURES = {
    "ising": "Neighbours that agree, and no map",
    "agree": "How much should neighbours agree?",
    "honest": "Is the chance of a pixel honest?",
    "sizes": "Is it worth it?",
}


if __name__ == "__main__":
    f, other = fit("neighbours"), variation()
    chosen, alone = f["best_chosen"], f["rows"][0]
    share = lambda h: [None if n < 50 else thin(t / n, 3) for t, n in zip(h["true"], h["count"], strict=True)]
    draw(
        "neighbours",
        "methane-neighbours",
        FIGURES,
        dict(
            ising=thin([{k: r[k] for k in ("beta", "alike", "lean")} for r in f["ising"]], 3),
            shown=[dict(rate=r, map=packed(s["map"], 20), truth=bits(s["truth"]), chance=packed(s["chance"], 100),
                        masks=[dict(beta=float(b), on=bits(m)) for b, m in s["masks"].items()], draws=[bits(m) for m in s["draws"]])
                   for r, s in zip((311, 548), f["shown"].values(), strict=True)],
            honest={k: share(h) for k, h in zip(("weak", "best"), f["honest"].values(), strict=True)} | dict(edges=[round(100 * e, 1) for e in next(iter(f["honest"].values()))["edges"]]),
            ways=[
                way("each pixel alone", "f4", alone["test"]),
                way("neighbours, pieces by evidence", "f1", chosen["test"]),
                way("total variation, two lines", "muted", other),
            ],
        ),
    )  # fmt: skip
