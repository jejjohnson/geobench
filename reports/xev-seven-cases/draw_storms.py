"""The figures of tutorial 24.4, from the saved fits. Nothing is fitted here."""

from cases import read
from fit_storms import CONFIG as FIT
from panels import draw, thin


FIGURES = {
    "gales": "The gales of 74 winters",
    "months": "How many gales a month brings",
    "effects": "What one unit of the NAO does",
    "curves": "How rare a wind is, by the NAO",
    "share": "More gales, or stronger ones",
    "skill": "What a forecast of the NAO is worth",
}


if __name__ == "__main__":
    fit = read("storms")
    hidden = {k: fit[k] for k in ("gains", "skill", "by_skill", "forecast")}
    draw(
        "winter_storms",
        "north-sea-winter-storms",
        FIGURES,
        dict(
            gale=FIT["gale"],
            time=fit["storms"]["time"],
            speed=fit["storms"]["speed"],
            nao=thin(fit["storms"]["nao"], 3),
            month_nao=thin(fit["nao"], 3),
            count=fit["count"],
            lows=fit["lows"],
            event=thin(fit["event"], 4),
            effect=thin(fit["effect"], 4),
            lines=thin({k: v["effect"] for k, v in fit["lines"].items()}, 4),
            speeds=thin(fit["speeds"], 4),
            states=thin(fit["states"], 4),
            unknown=thin(fit["unknown"], 4),
            ratio=thin(fit["ratio"], 4),
            **thin(hidden, 4),
        ),
    )
