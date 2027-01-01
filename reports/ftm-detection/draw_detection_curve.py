"""The figures of tutorial 25.1, from the saved numbers. Nothing is computed here."""

from figuring import HERE, bands, draw, fit, thin

from geobench.tutorials.settings import read_settings


FIGURES = {
    "by_hand": "Fit the curve yourself",
    "curve": "Five tests with a meter on the gas",
    "shapes": "Four shapes through the same dots",
    "reaches": "One instrument, three limits",
    "separated": "When nothing overlaps",
}
CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit_curves.py")


def one(a):
    """What the figures need of one test."""
    return dict(
        {k: a[k] for k in ("rate", "seen", "blanks", "false")},
        bins=[
            dict(
                at=b["middle"],
                n=b["passes"],
                k=b["seen"],
                lo=b["band"][0],
                hi=b["band"][1],
            )
            for b in a["bins"]
        ],
        band=bands(a["shapes"]["logistic"]["band"]),
        half=a["shapes"]["logistic"]["half"],
        slope=a["shapes"]["logistic"]["slope"],
        reaches=a["shapes"]["logistic"]["reaches"],
        line=a["line"],
        scores=dict(
            {s: c["left_out"] for s, c in a["shapes"].items()},
            plain=a["plain"]["left_out"],
            line=a["line"]["left_out"],
            constant=a["constant"],
        ),
    )


if __name__ == "__main__":
    f = fit("curves")
    insight = f["aircraft"]["insight"]
    shapes = {
        s: dict(peak=c["peak"], tiny=c["tiny"]["best"])
        for s, c in insight["shapes"].items()
    }
    shapes["plain"] = dict(peak=insight["plain"]["peak"], tiny=insight["plain"]["tiny"])
    draw(
        "detection_curve",
        "methane-detection-curve",
        FIGURES,
        dict(
            grid=thin(f["grid"], 5),
            tests={n: thin(one(a), 4) for n, a in f["aircraft"].items()},
            shapes=thin(shapes, 4),
            fit=insight["shapes"]["logistic"]["fit"],
            wells=FIT["wells"],
            tiny=FIT["tiny"],
            shares=FIT["shares"],
            start=CONFIG["start"],
            ends=CONFIG["ends"],
        ),
    )
