"""The figures of tutorial 17.1, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, leak, thin, way


FIGURES = {
    "blurs": "Squint at a leak",
    "cut": "An edge and one bad pixel",
    "noise": "What a blur leaves of the noise",
    "worth": "Found and drawn",
}


if __name__ == "__main__":
    f = fit("smooth")
    of = lambda name, much: next(r for r in f["ways"][name] if r["much"] == much)
    best = f["best"]
    draw(
        "smooth",
        "methane-smooth",
        FIGURES,
        dict(
            leaks=leak("bent"),
            cut=thin(f["cut"], 3),
            noise=[{k: thin(r[k], 3) for k in ("much", "noise", "white")} for r in f["ways"]["gaussian"]],
            worth=[
                way("no smoothing", "muted", of("gaussian", 0.0)["test"]),
                way("Gaussian", "f4", of("gaussian", best["gaussian"])["test"]),
                way("median", "f3", of("median", best["median"])["test"]),
                way("total variation", "f1", of("variation", 1.0)["test"]),
            ],
        ),
    )
