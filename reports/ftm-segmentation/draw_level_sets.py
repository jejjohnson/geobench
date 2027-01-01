"""The figures of tutorial 17.7, from the saved numbers. Nothing is computed here."""

from drawing import bits, draw, fit, packed, thin, way


FIGURES = {
    "front": "An edge that moves",
    "price": "What a longer edge costs",
    "start": "Where the edge starts",
    "worth": "The best mask of this chapter so far",
}


if __name__ == "__main__":
    f, two = fit("level_sets"), fit("two_thresholds")
    best = next(r for r in f["flat"] if r["part"] == "test" and (r["weight"], r["low"]) == (f["best"]["weight"], f["best"]["low"]))
    mean = lambda v: thin(sum(v) / len(v), 3)
    test = f["test"]
    draw(
        "level_sets",
        "methane-level-sets",
        FIGURES,
        dict(
            fronts=[
                dict(map=packed(s["map"], 20), truth=bits(s["truth"]), steps={p: {k: bits(m) for k, m in v.items()} for p, v in s["steps"].items()})
                for s in f["shown"]
            ],
            price=[dict(length=float(n.split()[1]), overlap=mean(v), by=thin(v, 3)) for n, v in test.items() if n.startswith("front")],
            start=[dict(side=int(n.split()[1]), overlap=mean(v)) for n, v in test.items() if n.startswith("checker")],
            lines=mean(test["two lines"]),
            worth=[
                way("blur, two lines", "f4", next(r for r in two["rows"] if r["low"] == 0.6)["test"]),
                way("total variation, two lines", "f1", best),
            ],
        ),
    )  # fmt: skip
