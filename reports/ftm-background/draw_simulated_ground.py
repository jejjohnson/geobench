"""The figures of tutorial 14.3, from the saved numbers."""

from figures import draw, fit, grid, picture

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "build": "One pixel of Buenos Aires, built from its parts",
    "pictures": "The city and its copies",
    "judge": "Can a judge tell the copy from the city?",
    "camera": "What the copy misses, band by band",
    "wrong": "The wrong Sun and the wrong water",
}


if __name__ == "__main__":
    f, m = fit("simulate"), grid("simulate")
    names = list(f["judge"])
    top, bottom, left, right = CONFIG["window"]
    draw(
        "simulated_ground",
        "methane-simulated-ground",
        FIGURES,
        dict(
            size=[right - left, bottom - top],
            pictures=[picture(m[n.replace(" ", "_").replace("'", "")][top:bottom, left:right]) for n in ["real", *names]],
            names=names,
            nm=thin(f["nm"], 5),
            know=f["know"],
            feels=f["feels"],
            sun=thin(f["sun"]),
            pixel=[dict(row=p["row"], column=p["column"], real=thin(p["real"]), surface=thin(p["surface"]), air=thin(p["air"]), steps={n: thin(v) for n, v in p["steps"].items()}) for p in f["pixel"]],
            judge=thin(f["judge"]),
            faked=thin(f["faked"]),
            camera=thin(f["camera"]),
            band=thin(f["band"], 3),
            away=thin(f["away"], 3),
            without=thin(f["without"], 3),
            wrong=thin(f["wrong"], 3),
            water=thin(f["water"], 3),
        ),
    )
