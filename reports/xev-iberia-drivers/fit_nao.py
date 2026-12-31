"""Tutorial 7.2: the wettest five days of the winter in a GEV whose location follows the North Atlantic Oscillation, in one cell and in all of them. Writes `fits/nao.json` and `fits/nao.npz`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from laws import (
    ENDS,
    HERE,
    both,
    chance,
    factor,
    foreseen,
    level,
    posterior,
    posteriors,
    shift,
    three,
)
from maps import cell_of, warming
from pyrox_xtreme.primitives import (
    gev_return_level,
    gev_survival,
    nonstationary_return_level,
)
from rain import daily, index_in, wettest, whole_season

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PRIOR, PERIOD = CONFIG["prior"], CONFIG["period"]
FIRST, LAST = CONFIG["years"]
WINTERS = np.arange(FIRST, LAST + 1)
MANY = len(WINTERS)
PART = np.arange(MANY) % CONFIG["folds"]
KEY = jax.random.PRNGKey(CONFIG["seed"])


def drivers():
    """One value for each winter: the two patterns of the air pressure, and the globe of the year before its January."""
    globe = warming()[-MANY:]
    return dict(
        nao=index_in("nao", CONFIG["winter"], WINTERS),
        ea=index_in("ea", CONFIG["winter"], WINTERS),
        globe=globe - globe.mean(),
    )


def hidden(records, columns, law=shift, many=None):
    """The log-score of each winter, from the fit that didn't see it: (record, winter). The records and the covariates have a first axis for the record."""
    n, folds = len(records), CONFIG["folds"]
    seen = (PART[None] != np.arange(folds)[:, None]).astype(float)
    more = dict(many=many) if many else {}
    v, _ = posteriors(
        jax.random.split(KEY, n * folds),
        np.repeat(records, folds, 0),
        np.repeat(columns, folds, 0),
        np.tile(seen, (n, 1)),
        prior=PRIOR,
        law=law,
        **more,
    )
    v = v.reshape(n, folds, *v.shape[1:])
    scores = [
        np.stack([foreseen(u, y, x, law) for u in fits])[PART, np.arange(MANY)]
        for fits, y, x in zip(v, records, columns, strict=True)
    ]
    return np.array(scores)


def one_fit(y, x, law=shift):
    v, worth = posterior(KEY, y, x, prior=PRIOR, law=law)
    v, k = np.asarray(v), x.shape[1]
    return v, dict(
        worth=float(worth),
        effects=[three(v[:, 1 + j]) for j in range(k)],
        scale=three(np.exp(v[:, 1 + k])),
        shape=three(v[:, -1]),
        hidden=float(hidden(y[None], x[None], law).sum()),
        kept=v[: CONFIG["kept"]].tolist(),
    )


@jax.jit
def over_all_winters(v, columns, periods):
    """The level that is passed once in T winters if each winter of the record is as likely as the others: (draw, period)."""
    at = jax.vmap(
        lambda u: jax.vmap(
            lambda t: nonstationary_return_level(
                t, *(jnp.broadcast_to(p, MANY) for p in shift(u, columns)), time_axis=0
            )
        )(periods)
    )
    return jax.lax.map(lambda u: at(u[None])[0], v, batch_size=64)


def who_brings(v, columns, level):
    """The share of the chance to pass a level that each winter of the record brings, a mean over the draws."""
    over = jax.vmap(lambda u, z: gev_survival(z, *shift(u, columns)))(v, level)
    return np.asarray((over / over.sum(1, keepdims=True)).mean(0))


def with_a_forecast(y, nao):
    """What an index that is only guessed is worth. The guess has the spread of the index and a given correlation with it."""
    asked, rng = CONFIG["forecast"], np.random.default_rng(CONFIG["seed"])
    middle, spread, out = nao.mean(), nao.std(), []
    still = hidden(y[None], np.zeros((1, MANY, 0)), many=asked["draws"]).sum()
    for skill in asked["skills"]:
        noise = rng.standard_normal((asked["copies"], MANY))
        noise -= noise.mean(1, keepdims=True)
        along = (nao - middle) / spread
        # take out what the noise has of the index, so that the correlation is the one that was asked for
        noise -= (noise @ along)[:, None] * along / (along @ along)
        noise /= noise.std(1, keepdims=True)
        guess = middle + spread * (skill * along + np.sqrt(1 - skill**2) * noise)
        score = hidden(
            np.tile(y, (len(guess), 1)), guess[:, :, None], many=asked["draws"]
        )
        out.append(three(score.sum(1) - still))
    return dict(skills=asked["skills"], gain=out)


def every_place(tops, nao):
    """The effect of the index in every cell, in units of the mean of its maxima, and the least that the draws of a cell are worth."""
    y, many = (tops / tops.mean(0)).T, tops.shape[1]
    x = np.broadcast_to(nao[:, None], (many, MANY, 1))
    v, worth = posteriors(
        jax.random.split(KEY, many),
        y,
        x,
        np.ones((many, MANY)),
        prior=PRIOR,
        many=CONFIG["map_draws"],
    )
    if worth.min() < CONFIG["least"]:
        raise RuntimeError(f"the draws of a cell are worth too few: {worth.min()}")
    return np.quantile(v[:, :, 1], ENDS, axis=1).T, float(worth.min())


if __name__ == "__main__":
    rain, when = daily()
    months = CONFIG["winter"]
    tops = wettest(rain, when, months, WINTERS)
    day = wettest(rain, when, months, WINTERS, run=1)
    total = whole_season(rain, when, months, WINTERS)
    drive = drivers()
    nao = drive["nao"]
    here = cell_of(CONFIG["place"])
    unit = tops[:, here].mean()
    y = tops[:, here] / unit

    designs = dict(
        still=[],
        nao=["nao"],
        ea=["ea"],
        globe=["globe"],
        nao_ea=["nao", "ea"],
        nao_globe=["nao", "globe"],
    )
    fits, draws = {}, {}
    for name, chosen in designs.items():
        # the design matrix without its ones: `shift` has the level apart
        columns = np.array([drive[c] for c in chosen]).reshape(-1, MANY).T
        draws[name], fits[name] = one_fit(y, columns)
    x = nao[:, None]
    for name, law in (("factor", factor), ("both", both)):
        _, fits[name] = one_fit(y, x, law)

    # the levels: of the law that stands still, of a winter whose index is known, and of a winter that we know nothing of
    periods = np.geomspace(*CONFIG["periods"][:2], CONFIG["periods"][2])
    periods = np.sort(np.append(periods, PERIOD))
    at = int(np.searchsorted(periods, PERIOD))
    v = draws["nao"]
    any_winter = np.asarray(over_all_winters(v, x, periods))
    still = np.asarray(
        jax.vmap(lambda u: gev_return_level(periods, u[0], jnp.exp(u[1]), u[2]))(
            draws["still"]
        )
    )
    known = {str(a): three(level(PERIOD, v, [a]) * unit) for a in CONFIG["known"]}
    # how often a winter with such an index passes the level that any winter passes once in 100 years
    once = np.median(any_winter[:, at])
    often = {str(a): three(chance(once, v, [a])) for a in CONFIG["known"]}
    share = who_brings(v, x, any_winter[:, at])

    # the same index for other sums of rain, in this cell
    sums = {}
    for name, of in (("day", day), ("five", tops), ("winter", total)):
        z = of[:, here] / of[:, here].mean()
        _, one = one_fit(z, x)
        _, none = one_fit(z, np.zeros((MANY, 0)))
        sums[name] = dict(
            mean=float(of[:, here].mean()),
            effect=one["effects"][0],
            gain=one["hidden"] - none["hidden"],
        )
    halves = {}
    for name, seen in (
        ("first", CONFIG["halves"] > WINTERS),
        ("second", CONFIG["halves"] <= WINTERS),
    ):
        u, _ = posterior(KEY, y, x, seen.astype(float), prior=PRIOR)
        halves[name] = three(u[:, 1])

    cube, worth = {}, {}
    for name, of in (("five", tops), ("day", day)):
        cube[name], worth[name] = every_place(of, nao)
    away = {}
    for name in (CONFIG["place"], *CONFIG["others"]):
        c = cell_of(name)
        z = tops[:, c] / tops[:, c].mean()
        u, one = one_fit(z, x)
        _, none = one_fit(z, np.zeros((MANY, 0)))
        away[name] = dict(
            mean=float(tops[:, c].mean()),
            effect=one["effects"][0],
            gain=one["hidden"] - none["hidden"],
        )
    out = dict(
        years=[FIRST, LAST],
        unit=float(unit),
        maxima=tops[:, here].tolist(),
        drivers={k: d.tolist() for k, d in drive.items()},
        together=np.corrcoef([*drive.values()]).tolist(),
        fits=fits,
        periods=periods.tolist(),
        any=np.array(three(any_winter * unit)).tolist(),
        still=np.array(three(still * unit)).tolist(),
        known=known,
        often=often,
        share=share.tolist(),
        low=dict(
            winters=int((nao < CONFIG["low"]).sum()),
            share=float(share[nao < CONFIG["low"]].sum()),
        ),
        sums=sums,
        halves=halves,
        forecast=with_a_forecast(y, nao),
        others=away,
        map={
            name: dict(
                worth=worth[name],
                effect=np.quantile(e[:, 0], ENDS).tolist(),
                drier=float((e[:, 2] < 0).mean()),
                wetter=float((e[:, 1] > 0).mean()),
            )
            for name, e in cube.items()
        },
    )
    (HERE / "fits/nao.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(HERE / "fits/nao.npz", **cube, mean=tops.mean(0))
    for f in fits.values():
        f.pop("kept")
    for k in ("maxima", "drivers", "periods", "share"):
        out.pop(k)
    out["any"], out["still"] = out["any"][at], out["still"][at]
    print(json.dumps(out))
