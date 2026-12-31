"""The figures of the page on renewal processes, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-old-faithful-gaps/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/renewal.mjs`, the module with every figure that pyrox's page
loads (`docs/xtreme/figures/renewal.mjs`). The same files go to `docs/apps/browser/data/`, for the page of the bench
`old-faithful-gaps` in the browser.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from gaps import CONFIG as KEPT, HERE, eruptions, law_of
from scipy import stats

from geobench.tutorials.figures import (
    figure_module,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


REPORTS = HERE.parent
CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit.py")
BROWSER = REPORTS.parent / "docs/apps/browser/data/old-faithful-gaps"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
}
FIGURES = {
    "days": "Fifteen days of eruptions, and the same number without a memory",
    "shape": "One number from bursts to a clock",
    "gaps": "The gaps between eruptions, and six laws",
    "wait": "How long you still have to wait",
    "pairs": "Each gap and the next one",
}


def shapes(rng):
    """Gamma gaps with a mean of 1 for each shape: where the events are, and the hazard."""
    levels = rng.random(CONFIG["events"])
    at = np.arange(1, 61) / 60 * CONFIG["until"]
    out = []
    for k in CONFIG["shapes"]:
        law = stats.gamma(k, scale=1 / k)
        out.append(
            dict(
                k=k,
                events=rounded(np.cumsum(law.ppf(levels)), 2),
                hazard=rounded(np.exp(law.logpdf(at) - law.logsf(at)), 3),
            )
        )
    return out


def made(fit, table):
    """As many gaps from the law without a memory and from the one with two groups, at the medians of their parameters. They add up to the length of the record."""
    keys = jax.random.split(jax.random.PRNGKey(CONFIG["seed"]), 2)
    out = {}
    for (word, name), key in zip(
        (("none", "exponential"), ("two", "two")), keys, strict=True
    ):
        p = {k: jnp.asarray(v[0]) for k, v in fit["laws"][name]["draws"].items()}
        gaps = np.asarray(law_of(name, p, False).sample(key, (len(table),)))
        out[word] = rounded(gaps * table.gap.sum() / gaps.sum(), 1)
    return out


def waiting(curves):
    """The wait that is left at each minute, as long as enough gaps are still open."""
    many = sum(a >= CONFIG["least"] for a in curves["alive"])
    return dict(
        left=rounded(curves["left"][:many], 1),
        soon=rounded(curves["soon"][:many], 3),
    )


def figure_data():
    fit = json.loads((HERE / "fits/fit.json").read_text())
    table, rng = eruptions(), np.random.default_rng(CONFIG["seed"])
    laws = fit["laws"]
    base = laws["exponential"]["hidden"]["total"]
    bins = np.arange(CONFIG["first"], CONFIG["last"] + 1, CONFIG["bin"])
    count = {
        k: np.histogram(table.gap[table.before == b], bins)[0].tolist()
        for k, b in (("short", False), ("long", True))
    }
    return dict(
        gap=rounded(table.gap, 0),
        before=table.before.astype(int).tolist(),
        mean=round(fit["mean"], 1),
        long=KEPT["long"],
        soon=FIT["soon"],
        made=made(fit, table),
        shapes=shapes(rng),
        until=CONFIG["until"],
        bins=dict(first=CONFIG["first"], wide=CONFIG["bin"], **count),
        laws={
            k: dict(
                numbers=v["numbers"],
                gain=round((v["hidden"]["total"] - base) / fit["gaps"], 2),
                wide=round(v["hidden"]["width"]),
                density=rounded(v["density"], 5)
                if k != "last"
                else {q: rounded(w, 5) for q, w in v["density"].items()},
            )
            for k, v in laws.items()
        },
        share=round(fit["kinds"]["short"]["gaps"] / fit["gaps"], 4),
        wait=dict(
            none=waiting(laws["exponential"]["next"]),
            two=waiting(laws["two"]["next"]),
            short=waiting(laws["last"]["next"]["short"]),
            long=waiting(laws["last"]["next"]["long"]),
        ),
    )


if __name__ == "__main__":
    if KEPT["inside"] != 0.9:
        raise ValueError(
            "the figures, and the page around them, are written for a 90 % range"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_renewal.md",
        [HERE / "geyser.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        sizes = write_figures(
            folder, "renewal", module, FIGURES, REPORTS / "gp-four-forms/start.css"
        )
        print(sizes)
