"""The figures of tutorial 16.4, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, ways

from geobench.tutorials.digits import thin


FIGURES = {
    "race": "Four detectors, the same leaks",
    "promise": "How many false finds you allow",
    "who": "Who finds which leak",
    "under": "By the ground under the leak",
    "fooled": "Three trainings of the same network",
}
RUNS = {
    "city_smooth": "city",
    "desert_ragged": "desert",
    "city_ragged": "city",
    "farmland_ragged": "both",
    "desert_published": "desert",
    "city_published": "city",
}


if __name__ == "__main__":
    f = fit("fair")
    trials = {r: fit(f"trials_{r}") for r in RUNS}
    words = lambda r: {
        "filter": "filter, chapter 13",
        "t law": "heavy tails, 13.6",
        "t law, blurred": "heavy tails, blurred",
        RUNS[r]: "network",
    }
    falses = ["3", "10", "30"]
    seeds = {
        g: ways(
            trials[f"{g}_ragged"],
            {
                "t law, blurred": "heavy tails, blurred",
                g: "network, first training",
                f"{g}_b": "network, second training",
                f"{g}_c": "network, third training",
                f"{g}_score": "network, sees the filter's map alone",
            },
            "10",
        )
        for g in ("desert", "city")
    }
    draw(
        "fair",
        "methane-fair",
        FIGURES,
        dict(
            rates=thin(trials["city_ragged"]["rates"]),
            race={
                r: {k: ways(t, words(r), k) for k in (*falses, "turned 10")}
                for r, t in trials.items()
            },
            share={
                r: {
                    w: {k: thin(t["ways"][n]["falses"][k]["share"]) for k in falses}
                    for n, w in words(r).items()
                }
                for r, t in trials.items()
            },
            pairs={r: thin(f[r]["pairs"]) for r in RUNS},
            grounds={r: thin(f[r]["grounds"]) for r in RUNS},
            seeds=seeds,
        ),
    )
