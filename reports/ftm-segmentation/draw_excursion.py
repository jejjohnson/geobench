"""The figures of tutorial 17.14, from the saved numbers. Nothing is computed here."""

from drawing import bits, draw, fit, np, packed, thin


FIGURES = {
    "coins": "Sure of each, unsure of all",
    "field": "Where is there gas for sure?",
    "promise": "Does the promise hold?",
    "caught": "What a sure region leaves out",
}


if __name__ == "__main__":
    f = fit("excursion")
    levels = list(next(iter(next(iter(f["shown"].values())).values()))["together"])
    shown = [
        [dict(rate=r, map=packed(s["map"], 20), gas=packed(s["gas"], 50), mean=packed(s["mean"], 100), sd=thin(s["sd"], 3),
              draws=[packed(d, 50) for d in s["draws"][:2]], together=[packed(np.maximum(s["together"][z], 1e-4), 200) for z in levels])
         for r, s in zip((311, 548, 965, 1700), leaks.values(), strict=True)]
        for leaks in f["shown"].values()
    ]  # fmt: skip
    real = [r for r in f["rows"] if r["level"] == float(levels[0])]
    sizes = sorted({r["size"] for r in real})
    draw(
        "excursion",
        "methane-excursion",
        FIGURES,
        dict(
            names=list(f["shown"]),
            levels=[float(z) for z in levels],
            shown=shown,
            own=thin(f["own"], 3),
            real=[thin({k: r[k] for k in ("size", "sure", "rule", "all_right", "nearly", "right", "caught", "pixels")}, 3) for r in real],
            sizes=sizes,
        ),
    )  # fmt: skip
