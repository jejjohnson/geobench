"""The fits of tutorial 20.2: a source that switches on and off, one chain for all.

pixi run dvc repro reports/xev-permian-looks/dvc.yaml:fit_on_off
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from chain import (
    LEVELS,
    described,
    filtered,
    fitted,
    loglik,
    logprior,
    looked_again,
    made,
    sources_of,
    told,
)
from drawing_lots import posterior
from looks import HERE, all_looks, between, panel

from geobench.tutorials.settings import read_settings

CONFIG = read_settings(__file__)


def timelines(q, looks, table):
    """The chance that a source is on, all the time, from the looks up to then."""
    source = jax.tree.map(lambda a: a[0], sources_of(q))
    given = told(q, looks)
    out = []
    of = table.groupby("source").seen.agg(["size", "sum"])
    for want in CONFIG[
        "shown"
    ]:  # sources with many looks and about so large a share seen
        enough = of[(of["size"] >= CONFIG["looks_shown"])]
        i = int((enough["sum"] / enough["size"] - want).abs().idxmin())
        n = int(of["size"][i])
        _, after = filtered(source, given.days[i], given.given[i], given.real[i])
        curve = []
        for k in range(n):
            until = (
                given.days[i, k + 1]
                if k + 1 < n
                else given.days[i, k] + CONFIG["after"]
            )
            times = np.linspace(given.days[i, k], until, CONFIG["points"])
            curve.append(
                np.c_[
                    times,
                    source.prob_on_after(
                        after[k], jnp.asarray(times) - given.days[i, k]
                    ),
                ]
            )
        mine = table[table.source == i]
        out.append(
            dict(
                source=i,
                days=mine.days.round(4).tolist(),
                seen=mine.seen.astype(int).tolist(),
                rate=[None if np.isnan(r) else round(r) for r in mine.rate],
                curve=np.concatenate(curve).round(4).tolist(),
            )
        )
    return out


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    table = all_looks()
    looks = panel(table)
    fits = {}
    for name, listed in (("listed", True), ("any", False)):
        start_at, _ = fitted(looks, 1, listed=listed)
        draws, best, worth = posterior(
            lambda q, listed=listed: loglik(q, looks, listed).sum() + logprior(q),
            start_at,
            rng,
        )
        fits[name] = {k: between(v[:, 0]) for k, v in described(draws).items()} | dict(
            line={
                k: between(draws[k])
                for k in ("half", "power", "blur", "ceiling", "read")
            },
            half=between(np.exp(draws["half"])),
            levels=between(
                np.asarray(
                    jax.nn.softmax(
                        jnp.c_[draws["levels"], np.zeros(len(draws["half"]))], -1
                    )
                )
            ),
            best={k: np.asarray(v).tolist() for k, v in best.items()},
            worth=worth,
        )
        if listed:
            chosen = best

    edges = np.asarray(CONFIG["gaps"], float)
    count, share, apart = looked_again(looks, edges)
    copies = [
        looked_again(made(chosen, looks, rng)[0], edges)[1:]
        for _ in range(CONFIG["copies"])
    ]
    fit = dict(
        looks=len(table),
        sources=len(looks.days),
        seen_per_look=float(table.seen.mean()),
        first_look=float(looks.seen[:, 0].mean()),
        once=int((table.groupby("source").seen.sum() == 1).sum()),
        always=int((table.groupby("source").seen.mean() == 1).sum()),
        fits=fits,
        gaps=CONFIG["gaps"],
        again=dict(
            looks=count.tolist(),
            seen=share.tolist(),
            apart=apart.tolist(),
            model=between(np.array([c[0] for c in copies])),
            model_apart=between(np.array([c[1] for c in copies])),
        ),
        of_all=float(np.nanvar(looks.log_rate)),
        shown=timelines(chosen, looks, table),
        levels=np.asarray(LEVELS).tolist(),
    )
    (HERE / "fits/on_off.json").write_text(json.dumps(fit))
    for k, v in fit.items():
        if k != "shown":
            print(k, v)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
