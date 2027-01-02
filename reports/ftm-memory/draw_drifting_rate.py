"""The figures of tutorial 27.5, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin


FIGURES = {
    "curve": "A rate nobody can see",
    "uneven": "Too many, too few",
    "rivals": "Echo or drift?",
    "fakes": "A drift in disguise",
    "told": "Which one made it?",
    "ahead": "Tomorrow",
}


if __name__ == "__main__":
    f = fit("drift")
    machines = [
        dict(
            name=m["name"],
            leaks=m["leaks"],
            uneven=m["uneven"],
            gain={k: v["hidden"] for k, v in m["fits"].items()},
        )
        for m in f["machines"]
    ]
    best = f["machines"][-1]["fits"]
    tank = dict(f["tank"], gains={k: best[k]["gain"] for k in ("after", "drift")})
    draw(
        "drifting_rate",
        "methane-drifting-rate",
        FIGURES,
        thin(dict(machines=machines, tank=tank), 4),
    )
