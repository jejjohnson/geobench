"""Tutorial 13.1: a city that is several grounds, and a filter for each of them."""

import jax.numpy as jnp
import numpy as np
from grounds import kinds_of, mixture
from hunt import RATES, Judge, Scene, even, one_ground, piece, robust, save, weigh
from radtrax.retrieval.matched_filter import (
    ClusterBackground,
    apply_cluster_mf,
    estimate_cov_empirical,
    score_std,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def learn_each(values, clean, kinds, clusters):
    """The mean and the covariance of each kind of ground, from its clean pixels."""
    means, covariances = [], []
    for k in range(clusters):
        mine = values[clean & (kinds == k)][None]
        means.append(jnp.asarray(mine[0].mean(0)))
        covariances.append(estimate_cov_empirical(mine, means[-1]))
    return ClusterBackground(jnp.asarray(kinds), tuple(means), tuple(covariances))


def own_filters(values, background, target):
    """Each pixel read with the filter of its kind: the readings, and the noise that
    each kind's filter expects."""
    readings = np.asarray(apply_cluster_mf(values, background, jnp.asarray(target)))
    noise = [float(score_std(c, jnp.asarray(target))) for c in background.cov_operators]
    return readings, np.array(noise)


if __name__ == "__main__":
    s = Scene("city")
    flat = even(s.ln, s.clean)
    count = CONFIG["clusters"]
    fit = mixture(flat, s.clean, count)
    kinds = kinds_of(fit, flat)
    single, expected = one_ground(flat, s.clean, s.faint)
    background = learn_each(flat, s.clean, kinds, count)
    each, noise = own_filters(flat, background, s.faint)

    # learned on half of the blocks of rows, judged on the other half
    part = ((np.arange(s.shape[0]) // CONFIG["block"]) % 2 == 0)[:, None]
    there = s.clean & ~part
    held, _ = own_filters(flat, learn_each(flat, s.clean & part, kinds, count), s.faint)
    one_held, _ = one_ground(flat, s.clean & part, s.faint)

    def rows(k):
        mine, test = s.clean & (kinds == k), there & (kinds == k)
        light = s.light[mine].mean(0)
        relative = s.noise_at(light) / light
        w = weigh(np.asarray(background.cov_operators[k].as_matrix()), s.faint)[0]
        return dict(
            pixels=int(mine.sum()),
            light=float(light.mean()),
            one=float(single[mine].std()),  # with the filter of the whole city
            own=float(each[mine].std()),
            believes=float(noise[k]),
            held=float(held[test].std()),
            one_held=float(one_held[test].std()),
            instrument=float(np.sqrt(np.sum((w * relative) ** 2))),
            shift=float(single[mine].mean()),
        )

    judge = Judge(s)

    def plain(ln):
        readings, sigma = one_ground(even(ln, s.clean), s.clean, s.faint)
        return readings / sigma

    def clustered(ln, filters=True, anew=False):
        """Every step from the light with leaks in it. Only the mixture's fit stays as it
        was without them, unless it's to be fitted `anew`."""
        x = even(ln, s.clean)
        names = kinds_of(mixture(x, s.clean, count) if anew else fit, x)
        if filters:
            read, sigma = own_filters(x, learn_each(x, s.clean, names, count), s.faint)
            return read / sigma[names]
        # one filter, and only a zero and a noise for each kind
        read, _ = one_ground(x, s.clean, s.faint)
        out = np.zeros(s.shape)
        for k in range(count):
            mine = names == k
            those = read[mine & s.clean]
            out[mine] = (read[mine] - those.mean()) / those.std()
        return out

    chance = {
        "one filter": judge(plain),
        "one filter, a zero and a noise for each kind": judge(
            lambda ln: clustered(ln, filters=False)
        ),
        "a filter for each kind": judge(clustered),
        "a filter for each kind, fitted anew": judge(
            lambda ln: clustered(ln, anew=True)
        ),
    }
    show = CONFIG["show"]
    photo = s.light.mean(-1)
    save(
        "clusters",
        dict(
            clean=int(s.clean.sum()),
            square=s.square,
            pixel=s.size,
            bands=s.bands,
            expected=expected,
            robust=dict(one=robust(single[s.clean]), own=robust(each[s.clean])),
            spread=dict(
                one=float(single[s.clean].std()), own=float(each[s.clean].std())
            ),
            kinds=[rows(k) for k in range(count)],
            rates=RATES.tolist(),
            chance=chance,
            show=show,
            photo=piece(photo, show).tolist(),
            names=piece(kinds, show).tolist(),
            maps=dict(
                one=piece(single / expected, show).tolist(),
                own=piece(each / noise[kinds], show).tolist(),
            ),
            whole=dict(  # every second pixel of the whole scene
                photo=photo[::2, ::2].tolist(), names=kinds[::2, ::2].tolist()
            ),
            nm=s.nm.tolist(),
            middle=[
                np.exp(s.ln[s.clean & (kinds == k)]).mean(0).tolist()
                for k in range(count)
            ],
        ),
    )
