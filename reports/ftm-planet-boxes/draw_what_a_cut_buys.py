"""The figures of tutorial 31.5, from the saved numbers. Nothing is computed here."""

from geobench.tutorials.digits import thin

from drawing import draw, fit


FIGURES = {
    "tonne": "One tonne of each gas",
    "price": "What a tonne counts for",
    "flows": "Two taps, open for a century",
    "paths": "Four futures",
    "seen": "When the air shows it",
    "leak": "Your own leak",
}


if __name__ == "__main__":
    f = fit("cut")
    f["fossil"] = f["tonne"]["table"]["ipcc"]["gwp_fossil"]
    f["car"] = f["leak"]["car"]
    draw("what_a_cut_buys", "methane-what-a-cut-buys", FIGURES, thin(f, 5))
