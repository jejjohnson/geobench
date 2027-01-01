"""The figures of tutorial 13.4, from the saved numbers. Nothing is computed here."""

from figures import draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "rounds": "Round after round, the plume comes back",
    "share": "How much of the gas is read",
    "real": "The twelve real plumes, read twice",
}


def quantiles(way):
    """The middle and the range of 8 of 10 places, by round."""
    return {k: way[k] for k in ("left", "less")} | dict(known=way["known"][0])


if __name__ == "__main__":
    f = fit("two_passes")
    draw(
        "two_passes",
        "methane-two-passes",
        FIGURES,
        dict(
            noise=thin(f["noise"]),
            shown={
                side: dict(
                    truth=packed(one["truth"], 1.0),
                    rounds=[packed(m, 1.0) for m in one["rounds"]],
                )
                for side, one in f["shown"].items()
            },
            result=[
                dict(along=r["along"], rate=r["rate"])
                | thin({z: quantiles(r[z]) for z in ("one", "zeros")})
                for r in f["result"]
            ],
            real=thin(f["real"]),
        ),
    )
