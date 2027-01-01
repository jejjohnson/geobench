"""The numbers of tutorial 24.3: what stands on the ground, as a first guess."""

import jax.numpy as jnp
import numpy as np
from air import HOUR, Footprints
from field import NOISE, Field
from make_field import (
    CONFIG as MADE,
    chance_of,
    kind,
    read_plumes,
    read_sites,
    sources_of,
)
from plumax.coupled import Instrument, MaskedKPrior, infer_masked_k_sources
from scipy.spatial import cKDTree
from which import footprint_matrix, head, nearest, ranked, read_cases, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def held_out(rng):
    """Learn the chances in one half of the basin and name the leaking sites of the
    other: what the kinds are worth, in factors of the chance, and the leaks by kind."""
    site, area, tanks = read_sites()
    _, _, source = sources_of(read_plumes())
    far, close = cKDTree(site).query(source)
    leaking = np.unique(close[far < MADE["near"]])
    of = kind(area, tanks)
    square = np.floor(site / CONFIG["block"]).astype(int)
    _, square = np.unique(square, axis=0, return_inverse=True)
    gains = []
    for _ in range(CONFIG["halves"]):
        half = rng.permutation(square.max() + 1) % 2 == 0
        mine = half[square]
        c = chance_of(of[mine], of[leaking[mine[leaking]]])
        test = leaking[~mine[leaking]]
        # the chance of the site that leaks, over that of a site drawn blindly
        gains.append(np.mean(np.log(c[of[test]] / c[of[~mine]].mean())))
    return dict(
        gain=float(np.exp(np.mean(gains))),
        likely=np.exp(np.quantile(gains, [0.1, 0.9])).tolist(),
    )


def switches(field, footprints, rng):
    """Two neighbours leak at once: a switch and a rate for each of some sites."""
    rule = CONFIG["switches"]
    middle = field.sites.mean(0)
    some = np.argsort(np.hypot(*(field.sites - middle).T))[: rule["sites"]]
    matrix = (
        footprint_matrix(
            field.sites[some], np.radians(rule["toward"]), rule["wind"], footprints
        )
        * HOUR
        / NOISE
    )
    true = np.zeros(len(some))
    true[: rule["leaks"]] = rule["rates"]
    y = matrix @ true / HOUR + rng.normal(size=len(matrix))

    class Ready:
        """The footprints, as plumax's transport."""

        background = 0.0

        def column_response(self, instrument):
            return jnp.asarray(matrix)

    camera = Instrument(
        "camera", np.zeros((len(y), 2)), retrieval_variance=np.ones(len(y))
    )
    found = infer_masked_k_sources(
        {"camera": y},
        instruments=[camera],
        transport=Ready(),
        prior=MaskedKPrior(
            k_max=len(some),
            prior_active=rule["active"],
            emission_mean=rule["mean"] / HOUR,
            emission_std=rule["std"] / HOUR,
            background_std=rule["background"],
        ),
        num_warmup=rule["warmup"],
        num_samples=rule["draws"],
        seed=rule["seed"],
    )
    on = np.asarray(found.active)
    rate = np.where(on, np.asarray(found.emission_rate), np.nan) * HOUR
    return dict(
        sites=field.sites[some].tolist(),
        true=true.tolist(),
        on=on.mean(0).tolist(),
        rate=[
            float(np.nanmedian(r)) if o.any() else None
            for r, o in zip(rate.T, on.T, strict=True)
        ],
    )


if __name__ == "__main__":
    field, footprints = Field(), Footprints()
    rng = np.random.default_rng(CONFIG["seed"])
    cases = read_cases("kinds")
    truth = np.array([int(c["site"]) for c in cases])
    flat_ = np.ones(len(field.sites))
    # the chances given to the wrong kinds: those that leak most now leak least
    order = np.argsort(np.argsort(field.all["chance"]))
    turned = np.sort(field.all["chance"])[::-1][order][field.kind]
    ways = dict(flat=flat_, kinds=field.chance, turned=turned)
    out = {}
    for name, weight in ways.items():
        p = np.array([ranked(c, field, weight) for c in cases])
        out[name] = dict(
            right=float(np.mean(p[:, 1:].argmax(1) == truth)),
            three=float(
                np.mean(
                    [t in np.argsort(q[1:])[-3:] for q, t in zip(p, truth, strict=True)]
                )
            ),
            truth=float(np.exp(np.mean(np.log(p[np.arange(len(p)), truth + 1])))),
        )
    # the map, trusted more or less: each chance to some power
    first = np.array([ranked(c, field, flat_) for c in cases])
    second = np.array([ranked(c, field, field.chance) for c in cases])
    sweep = []
    for power in CONFIG["powers"]:
        w = field.chance**power
        p = first * np.append(1.0, w / w.mean())
        p /= p.sum(1, keepdims=True)
        best = p[:, 1:].argmax(1)
        sweep.append(
            dict(
                power=power,
                right=float(np.mean(best == truth)),
                truth=float(np.exp(np.mean(np.log(p[np.arange(len(p)), truth + 1])))),
                # of the sites alone, since every one of these leaks is at a site
                said=float(np.mean(p[:, 1:].max(1) / p[:, 1:].sum(1))),
            )
        )
    # the same if the wind were surer of itself: its evidence to some power
    surer = {}
    for name, w in dict(flat=flat_, kinds=field.chance).items():
        p = first ** CONFIG["surer"] * np.append(1.0, w / w.mean())
        surer[name] = float(np.mean(p[:, 1:].argmax(1) == truth))
    alone = field.chance / field.chance.sum()
    out["map"] = dict(
        right=float(alone.max()),
        three=float(np.sort(alone)[-3:].sum()),
        truth=float(np.exp(np.sum(alone * np.log(alone)))),
    )
    out["head"] = dict(
        right=float(np.mean([nearest(field.sites, head(c)) for c in cases] == truth))
    )
    # a case where the kinds turn the answer round
    a, b = first, second
    turned_to = (a[:, 1:].argmax(1) != truth) & (b[:, 1:].argmax(1) == truth)
    lost = (a[:, 1:].argmax(1) == truth) & (b[:, 1:].argmax(1) != truth)
    gain = np.where(turned_to, b[np.arange(len(b)), truth + 1], 0)
    shown = int(gain.argmax())
    real = held_out(rng)
    on = switches(field, footprints, rng)
    save(
        "prior",
        ways=out,
        sweep=sweep,
        surer=surer,
        count=len(cases),
        turned_to=int(turned_to.sum()),
        lost=int(lost.sum()),
        # of those that the map spoiled: the kinds of the real site and of the named one
        lost_from=np.bincount(field.kind[truth[lost]], minlength=6).tolist(),
        lost_to=np.bincount(field.kind[b[lost, 1:].argmax(1)], minlength=6).tolist(),
        real=real,
        switches=on,
        shown=dict(
            site=int(truth[shown]),
            rate=float(cases[shown]["rate"]),
            told=[float(cases[shown]["told_turn"]), float(cases[shown]["told_wind"])],
            seen=cases[shown]["seen"].tolist(),
            flat=a[shown].tolist(),
            kinds=b[shown].tolist(),
            turned=ranked(cases[shown], field, turned).tolist(),
        ),
    )
    print(out, sweep, surer, turned_to.sum(), lost.sum(), real, on)
