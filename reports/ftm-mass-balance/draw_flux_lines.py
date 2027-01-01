"""The figures of tutorial 19.3, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, flat, reading

from geobench.tutorials.digits import thin


FIGURES = {
    "line": "One line across the plume",
    "average": "How many lines it takes",
    "share": "How fast the gas moves on",
    "turned": "When the wind blows from elsewhere",
    "real": "Lines across four published plumes",
}


if __name__ == "__main__":
    f, picture = fit("lines"), fit("mask")["station"]
    draw(
        "flux_lines",
        "methane-flux-lines",
        FIGURES,
        dict(
            reading=reading(picture["reading"]),
            mask=flat(fit("mass")["outline"]),
            source=picture["source"],
            **{
                k: thin(f[k])
                for k in (
                    "distance",
                    "rate",
                    "true",
                    "read",
                    "middle",
                    "low",
                    "high",
                    "spans",
                    "apart",
                    "turned",
                    "real",
                )
            },
        ),
    )
