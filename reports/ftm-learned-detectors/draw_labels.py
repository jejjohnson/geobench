"""The figures of tutorial 16.3, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, packed, ways

from geobench.tutorials.digits import thin


FIGURES = {
    "places": "Trained here, tested there",
    "carried": "The same line on another ground",
    "rim": "Where the published outline stops",
    "masks": "One leak, five teachers",
    "mixtures": "Simulated, published, or both",
}
PLACES = {
    "filter": "the filter, no training",
    "noise": "trained on made-up noise",
    "desert": "trained on deserts",
    "city": "trained on cities",
    "both": "trained on both",
}
GROUNDS = ("desert", "city", "farmland")
MIXTURES = {
    "filter": "the filter, no training",
    "city": "simulated plumes only",
    "mostly": "1 published in 10",
    "mixed": "half and half",
    "real": "published plumes only",
    "city_strict": "simulated, strict masks",
    "city_forget": "simulated, half of the plumes unlabelled",
}


if __name__ == "__main__":
    f = fit("labels")
    trials = {g: fit(f"trials_{g}_ragged") for g in GROUNDS}
    shapes = {s: fit(f"trials_city_{s}") for s in ("ragged", "published")}
    nets = [n for n in PLACES if n != "filter"]
    draw(
        "labels",
        "methane-labels",
        FIGURES,
        dict(
            places={g: ways(t, PLACES, "10") for g, t in trials.items()},
            lines=trials["city"]["ways"]["city"]["lines"],
            counts={
                g: {n: t["ways"][n]["counts"] for n in nets} for g, t in trials.items()
            },
            words=PLACES,
            rims={
                n: dict(rows=thin(r["rows"]), outside=thin(r["outside"]))
                for n, r in f["rims"].items()
            },
            maps={n: packed(m) for n, m in f["maps"].items()},
            filter=packed(f["filter"], 20),
            gas=packed(f["gas"], 10),
            noise=thin(f["noise"]),
            said=thin(f["said"]),
            true=f["true"],
            mixtures={s: ways(t, MIXTURES, "10") for s, t in shapes.items()},
        ),
    )
