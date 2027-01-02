"""The figures of tutorial 3.4, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, reading
from fit_axis import CONFIG as AXIS

from geobench.tutorials.digits import thin


FIGURES = {
    "pictures": "One leak, picture after picture",
    "adding": "Two widths make the third",
    "draws": "Middles that the prior finds likely",
    "covered": "Cover a part of a real plume",
    "priors": "Three priors and a ruler, on new plumes",
}


if __name__ == "__main__":
    f = fit("axis")
    real = f["real"]
    maps = {f"p{k}": reading(v) for k, v in enumerate(f["pictures"])}
    maps |= {f"m{n}": reading(v) for n, v in f["means"].items()}
    columns = len(f["x"])
    draw(
        "wavy_axis",
        "methane-wavy-axis",
        FIGURES,
        dict(
            maps=maps,
            shown=len(f["pictures"]),
            counts=list(f["means"]),
            full=AXIS["full"],
            size=f["size"],
            zero=f["rows"][0],
            rows=len(f["pictures"][0]),
            columns=columns,
            x=f["x"],
            count=f["count"],
            burst=thin({k: f["burst"][k] for k in ("picture", "sway", "mean", "peak")}),
            told=thin(real["told"]),
            learned=thin(real["learned"] | {"ruler": real["ruler"]}),
            world=thin(f["world"]["learned"] | {"ruler": f["world"]["ruler"]}),
        ),
    )
