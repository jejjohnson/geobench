"""The figures of tutorial 12.1, from the saved numbers. Nothing is computed here."""

from figures import HERE, crop, draw, fit

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


FIGURES = {
    "pixel": "One pixel of the plume, and ground like it",
    "two": "Two channels, before and after whitening",
    "weights": "Three ways to weigh the channels",
    "channels": "How many channels it takes",
    "map": "The same desert, scored three ways",
}


if __name__ == "__main__":
    f = fit("matched_filter")
    draw(
        "matched_filter",
        "methane-matched-filter",
        FIGURES,
        dict(
            thin({k: f[k] for k in ("faint", "heard", "falling", "shown")}),
            nm=thin(f["nm"], 6),
            chosen=f["chosen"],
            around=read_settings(HERE / "fit_matched_filter.py")["around"],
            pair=dict(
                f["pair"],
                covariance=thin(f["pair"]["covariance"], 9),
                target=thin(f["pair"]["target"]),
                dots=thin(f["pair"]["dots"]),
                rich=thin(f["pair"]["rich"]),
            ),
            crop=crop(f["crop"], f["published"]),
        ),
    )
