"""The figures of tutorial 16.2, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, packed, photo, ways

from geobench.tutorials.digits import thin


FIGURES = {
    "tiles": "What the network learns from",
    "says": "A desert that it has never seen",
    "trust": "When it says 70 %, is it 70 %?",
    "needs": "What the network needs",
    "turned": "Finds on the ground upside down",
}
NETS = {
    "filter": "the filter's map, and a line",
    "desert": "the network",
    "desert_score": "it sees the filter's map alone",
    "desert_one": "trained on one desert",
    "desert_three": "trained on three deserts",
    "desert_smooth": "trained on smooth plumes",
    "noise": "trained on made-up noise",
}


if __name__ == "__main__":
    f, t = fit("unet"), fit("trials_desert_ragged")
    of = lambda n: {k: t["ways"][n][k] for k in ("lines", "counts", "under")}
    draw(
        "unet",
        "methane-unet",
        FIGURES,
        dict(
            tiles=[[packed(m, 20) for m in tile] for tile in f["tiles"]],
            maps=dict(
                filter=packed(f["maps"]["filter"], 20),
                network=packed(f["maps"]["network"]),
                mask=packed(f["maps"]["mask"], 1),
                light=photo(f["maps"]["light"]),
            ),
            sources=f["sources"],
            trust=thin(f["trust"]),
            falses=["3", "10", "30"],
            rows={k: ways(t, NETS, k) for k in ("3", "10", "30")},
            turned={n: of(n) for n in ("filter", "desert")},
        ),
    )
