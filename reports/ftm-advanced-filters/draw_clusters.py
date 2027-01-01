"""The figures of tutorial 13.1, from the saved numbers. Nothing is computed here."""

from figures import draw, fit, halves, packed, photo

from geobench.tutorials.digits import thin


FIGURES = {
    "kinds": "Four kinds of ground in Buenos Aires",
    "noises": "One noise for the city, and the noise of each kind",
    "maps": "The same piece of the city, read in two ways",
    "chance": "What it does for a leak",
}


WAYS = {
    "one filter": "one filter",
    "one filter, a zero and a noise for each kind": "one filter, own zero and noise",
    "a filter for each kind": "a filter for each kind",
}


if __name__ == "__main__":
    f = fit("clusters")
    draw(
        "clusters",
        "methane-clusters",
        FIGURES,
        dict(
            kinds=thin(f["kinds"]),
            expected=thin(f["expected"]),
            clean=f["clean"],
            photo=photo(f["whole"]["photo"]),
            names=packed(f["whole"]["names"], 1.0),
            maps={n: packed(m, 10.0) for n, m in f["maps"].items()},
            piece=dict(names=packed(f["names"], 1.0)),
            rates=thin(f["rates"]),
            share=thin({n: f["chance"][n]["share"] for n in WAYS}),
            halves=thin(halves(f["chance"], WAYS)),
        ),
    )
