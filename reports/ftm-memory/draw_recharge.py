"""The figures of tutorial 27.2, from the saved numbers. Nothing is computed here."""

from figuring import draw, fit, thin
from fit_memory import CONFIG as FIT
from site_record import TAILS


FIGURES = {
    "shapes": "Three kinds of memory",
    "hazard": "The tanks forget, slowly",
    "machines": "Five machines",
    "quiet": "After a quiet spell",
    "looks": "What a satellite can tell",
}


if __name__ == "__main__":
    f, null = fit("memory"), fit("after")["made"]
    # the shape at the tanks of made sites without a memory
    plain = sorted(m["joined"]["shapes"][-1] for m in null if m["effect"] == 0)
    ends = [plain[round(t * (len(plain) - 1))] for t in (*TAILS, 0.5)]
    draw(
        "recharge",
        "methane-recharge",
        FIGURES,
        thin(dict(f, null=ends, shift=FIT["shift"]), 4),
    )
