"""The figures of tutorial 20.2, from the saved numbers. Nothing is computed here."""

from drawing import draw, fit, reading

from geobench.tutorials.digits import thin


FIGURES = {
    "swap": "Change the leak and the wind together",
    "ridge": "Every pair of leak and wind that fits",
    "bars": "What the picture knows, one by one",
    "look": "The wind guessed from the look of the plume",
    "days": "Many pictures of the same leak",
}


if __name__ == "__main__":
    p, f = fit("picture"), fit("tradeoff")
    best = {n: p["straight"][n] for n in ("turn", "place", "width", "growth", "line")}
    draw(
        "rate_or_wind",
        "methane-rate-or-wind",
        FIGURES,
        dict(
            rate=f["rate"],
            wind=f["wind"],
            told=f["told"],
            source=p["source"],
            reading=reading(p["reading"]),
            rule=p["rule"],
            best=thin(best),
            bar=thin(f["bar"]),
            effective=f["effective"],
            own=thin(f["own"]),
            # without the growth of the width, which sits at the limit that we allow
            split=thin({k: v[:-1] for k, v in f["split"].items()}),
            look=thin(f["shape"]),
            days=thin(f["days"]),
        ),
    )
