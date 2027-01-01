"""The figures of tutorial 13.2, from the saved numbers. Nothing is computed here."""

from figures import draw, fit

from geobench.tutorials.digits import thin


FIGURES = {
    "eaten": "A small cluster eats the plume",
    "number": "What gets better with more clusters",
    "leak": "What more clusters do for a leak",
}


if __name__ == "__main__":
    f = fit("how_many_clusters")
    rows = [  # one cluster is one filter, whatever the way
        {w: r.get(w, r["hard"]) for w in ("hard", "shared", "soft")} | r
        for r in f["rows"]
    ]
    ways = ("hard", "shared", "soft")
    draw(
        "how_many_clusters",
        "methane-how-many-clusters",
        FIGURES,
        dict(
            small=thin(f["small"]),
            clusters=[r["clusters"] for r in f["rows"]],
            judged=[r["clusters"] for r in rows if "chance" in r["hard"]],
            bic=thin([r["bic"] for r in f["rows"]], 5),
            smallest=thin([r["hard"]["smallest"] for r in f["rows"]]),
            middle=thin({w: [r[w]["middle"] for r in rows] for w in ways}),
            half=thin(
                {
                    w: [r[w]["chance"]["half"] for r in rows if "chance" in r[w]]
                    for w in ways
                }
            ),
            likely=thin(
                {
                    w: [r[w]["chance"]["likely"] for r in rows if "chance" in r[w]]
                    for w in ways
                }
            ),
        ),
    )
