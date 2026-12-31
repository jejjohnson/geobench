"""The figures of tutorial 24.6, from the saved fits. Nothing is fitted here."""

import numpy as np
from cases import read
from fit_leak import CONFIG as FIT
from panels import draw, thin


FIGURES = {
    "looks": "Ten looks at one source",
    "tonnes": "How much it gave off in 17 days",
    "basin": "497 sources, two sums",
    "checks": "Two tests of the sums",
    "empty": "What an empty look means",
}


def even(shown, points=260):
    """The chance to be on at evenly spread moments, and always at the looks."""
    keep = np.unique(np.r_[np.linspace(0, len(shown["time"]) - 1, points).astype(int), np.searchsorted(shown["time"], np.round(shown["days"], 3)).clip(0, len(shown["time"]) - 1)])
    return {k: np.asarray(shown[k])[keep].tolist() for k in ("time", "on")} | dict(few=np.asarray(shown["few"])[:, keep].tolist())


if __name__ == "__main__":
    fit, checks = read("leak"), read("leak_checks")
    names = ("source", "days", "when", "seen", "rate", "wind", "slow", "tonnes", "average", "whole", "share", "on_share")
    draw(
        "methane_source",
        "permian-one-source",
        FIGURES,
        dict(
            rates=fit["rates"],
            days=thin(fit["days"], 4),
            shown=[{k: thin(s[k], 5) for k in names} | even(s) | dict(draws=thin(sorted(s["draws"]), 4)) for s in fit["shown"]],
            basin=thin(fit["basin"], 4),
            sources=dict(looks=fit["sources"]["looks"], seen=fit["sources"]["seen"], tonnes=thin(fit["sources"]["tonnes"], 3), average=thin(fit["sources"]["average"], 3), share=thin(fit["sources"]["share"], 3)),
            half_from=fit["half_from"],
            made=thin(checks["made"], 3),
            hidden=thin(checks["hidden"], 3),
            empties=thin(fit["empties"], 3),
            gone=FIT["fixed"]["gone"],
            before=FIT["fixed"]["looks_before"],
        ),
    )
