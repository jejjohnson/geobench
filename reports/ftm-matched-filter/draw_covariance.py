"""The figures of tutorial 12.3, from the saved numbers. Nothing is computed here."""

from figures import HERE, crop, draw, fit

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


FIGURES = {
    "values": "Few patterns hold nearly all the variance",
    "few": "The price of too few pixels",
    "pull": "How hard to pull",
    "maps": "The same desert, learned from 120 pixels",
}

WAYS = ("plain", "shrunk", "low rank", "noise added")


if __name__ == "__main__":
    f = fit("covariance")
    settings = read_settings(HERE / "fit_covariance.py")
    keys = ("best", "floor", "values", "speaks", "theory", "pulls", "sweep")
    draw(
        "covariance",
        "methane-covariance",
        FIGURES,
        dict(
            thin({k: f[k] for k in (*keys, "picked", "says")}),
            few={
                world: [{n: thin(r[n]) for n in WAYS if n in r} for r in runs]
                for world, runs in f["few"].items()
            },
            clean=f["clean"],
            pixels=f["pixels"],
            rank=settings["rank"],
            few_pixels=settings["maps"],
            crop=crop(
                {n: f["maps"][n] for n in (*WAYS, "all pixels")},
                fit("matched_filter")["published"],
            ),
        ),
    )
