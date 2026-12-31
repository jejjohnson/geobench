"""The fits of tutorial 20.4: many sources at once, and more than one kind of them.

pixi run dvc repro reports/xev-permian-looks/dvc.yaml:fit_kinds
"""

import json

import jax
import numpy as np
from chain import CONFIG as CHAIN
from chain import (
    by_kind,
    described,
    fitted,
    log_shares,
    loglik,
    logprior,
    looked_again,
    made,
    spread,
    told,
)
from drawing_lots import posterior
from looks import ENDS, HERE, all_looks, between, panel, parts

from geobench.tutorials.settings import read_settings

CONFIG = read_settings(__file__)


def belongs(q, looks):
    """The chance of each kind for each source, from all of its looks   (source, kind)."""
    given, _ = by_kind(q, told(q, looks))
    return np.asarray(jax.nn.softmax(given + log_shares(q)[:, None], 0)).T


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    table = all_looks()
    looks, part = panel(table), parts(table)
    S = len(part)
    hidden, whole, fits = {}, {}, {}
    for kinds, starts in zip(CONFIG["kinds"], CONFIG["starts"], strict=True):
        fits[kinds], _ = fitted(looks, kinds, seeds=range(starts))
        whole[kinds] = {
            k: np.round(v, 4).tolist() for k, v in described(fits[kinds]).items()
        } | dict(
            share=np.exp(np.asarray(log_shares(fits[kinds]))).tolist(),
            loglik=float(loglik(fits[kinds], looks).sum()),
        )
        scores = np.empty(S)
        for p in range(part.max() + 1):
            q, _ = fitted(looks, kinds, use=part != p, seeds=range(starts))
            scores[part == p] = np.asarray(loglik(q, looks))[part == p]
            if kinds == CHAIN["kinds"]:
                many = spread(q, looks, part != p)
                hidden.setdefault("many", np.empty(S))[part == p] = np.asarray(
                    loglik(many, looks)
                )[part == p]
        hidden[kinds] = scores
    again = rng.integers(0, S, (CONFIG["redrawn"], S))

    def gain(a, b):
        by = hidden[a] - hidden[b]
        return dict(
            all=[float(by.sum()), *np.quantile(by[again].sum(1), ENDS)],
            parts=[float(by[part == p].sum()) for p in range(part.max() + 1)],
        )

    K = CHAIN["kinds"]
    draws, best, worth = posterior(
        lambda q: loglik(q, looks).sum() + logprior(q), fits[K], rng
    )
    share = np.exp(np.asarray(jax.vmap(log_shares)(draws)))
    said = described(draws)
    kind = belongs(best, looks)
    seen = looks.seen.sum(1)
    sized = np.isfinite(looks.log_rate)
    size = np.where(sized, looks.log_rate, 0.0).sum(1) / np.where(
        sized.any(1), sized.sum(1), np.nan
    )
    edges = np.asarray(json.loads((HERE / "fits/on_off.json").read_text())["gaps"])
    copies = [
        looked_again(made(best, looks, rng)[0], edges)[1:]
        for _ in range(CONFIG["copies"])
    ]
    many = spread(best, looks)
    spreads = [
        looked_again(made(many, looks, rng)[0], edges)[1:]
        for _ in range(CONFIG["copies"])
    ]
    emitted = share * said["on"]
    fit = dict(
        looks=int(looks.real.sum()),
        places=int(looks.real.size),
        sources=S,
        whole=whole,
        gains={
            f"{b} over {a}": gain(b, a)
            for a, b in [*zip(CONFIG["kinds"], CONFIG["kinds"][1:]), (K, "many")]
        },
        many=dict(
            share=np.exp(np.asarray(log_shares(many))).round(4).tolist(),
            loglik=float(loglik(many, looks).sum()),
            model=between(np.array([c[0] for c in spreads])),
        ),
        fit={k: between(v) for k, v in said.items()}
        | dict(
            share=between(share),
            # among the sources that were seen at least once
            listed=kind.mean(0).tolist(),
            of_methane=between(emitted / emitted.sum(1, keepdims=True)),
            half=between(np.exp(draws["half"])),
            power=between(draws["power"]),
            ceiling=between(1 / (1 + np.exp(-draws["ceiling"]))),
            best={k: np.asarray(v).tolist() for k, v in best.items()},
            worth=worth,
        ),
        kinds=[
            [
                int(n),
                int(s),
                round(float(k), 3),
                None if np.isnan(z) else round(float(z), 2),
            ]
            for n, s, k, z in zip(looks.real.sum(1), seen, kind[:, 0], size)
        ],
        sure=float((kind.max(1) > ENDS[1]).mean()),
        # do the kinds differ in how large their plumes are?
        size=[
            float(
                np.nansum(kind[:, k] * np.nan_to_num(size))
                / kind[np.isfinite(size), k].sum()
            )
            for k in range(K)
        ],
        model=between(np.array([c[0] for c in copies])),
        model_apart=between(np.array([c[1] for c in copies])),
    )
    (HERE / "fits/kinds.json").write_text(json.dumps(fit))
    for k, v in fit.items():
        if k != "kinds":
            print(k, v)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
