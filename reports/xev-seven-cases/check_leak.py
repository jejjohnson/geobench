"""The checks of tutorial 24.6: made basins, whose methane is known, and flights that are hidden. Writes `fits/leak_checks.json`."""

from multiprocessing import get_context

import jax
import jax.numpy as jnp
import numpy as np
from cases import ENDS, HERE, save, three
from chain import CONFIG as CHAIN
from chain import fitted
from leak import histories, looked, made, many_histories, one_of, simple, total, with_hours
from looks import all_looks, panel

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(HERE / "fit_leak.py")


def checked():
    """Made basins, whose truth is known: each fitted with the numbers of a draw of the real fit that made it or of another."""
    o = CONFIG
    rng = np.random.default_rng(o["seed"] + 1)
    with np.load(HERE / "fits/leak_draws.npz") as kept:
        draws = dict(kept)
    looks, is_look, hours = with_hours(panel(all_looks()), o["every"])
    rows = []
    for k in jax.random.split(jax.random.key(o["seed"] + 1), o["made"]):
        a, b = jax.random.split(k)
        n = len(draws["half"])
        got, states = made(one_of(draws, rng.integers(n)), a, looks, is_look)
        truth = total(states, hours)
        _, s = many_histories(draws, rng.integers(0, n, o["made_draws"]), b, got, is_look)
        mine = total(s, hours)
        whole, share = simple(got.seen, got.log_rate, is_look, hours)
        lo, hi = np.quantile(mine, ENDS[1:], axis=0)
        ends = np.quantile(mine.sum(1), ENDS[1:])
        rows.append(
            dict(
                chain=mine.sum(1).mean() / truth.sum(),
                whole=whole.sum() / truth.sum(),
                share=share.sum() / truth.sum(),
                held=((lo <= truth) & (truth <= hi)).mean(),
                held_sum=float(ends[0] <= truth.sum() <= ends[1]),
                off_chain=np.abs(np.median(mine, 0) - truth).mean(),
                off_share=np.abs(share - truth).mean(),
            )
        )
    return {k: three([r[k] for r in rows]) if k != "held_sum" else float(np.mean([r[k] for r in rows])) for k in rows[0]}


def hide():
    """Half of the days of flights hidden, then the other half: the rate that the hidden looks read at each source (nothing seen is a zero), told from the others."""
    table = all_looks()
    day = np.floor(table.days)
    turn = np.searchsorted(np.unique(day), day) % CONFIG["halves"]
    rng = np.random.default_rng(CONFIG["seed"])
    key = jax.random.key(CONFIG["seed"] + 1)
    rows, seen_of = [], np.zeros(3)
    for h in range(CONFIG["halves"]):
        show = table[turn != h]
        ids = show.groupby("source").seen.any()
        # only sources that the shown looks put on the list, and that hidden ones went to
        ids = np.intersect1d(ids[ids].index, table[turn == h].source.unique())
        train = show[show.groupby("source").seen.transform("any")].copy()
        train["source"] = np.unique(train.source, return_inverse=True)[1]
        q, _ = fitted(panel(train), CHAIN["kinds"])
        both = table[table.source.isin(ids)].copy()
        hidden = (turn == h)[both.index]
        both["source"] = np.searchsorted(ids, both.source)
        looks = panel(both)
        place = both.groupby("source").cumcount().to_numpy()
        out = np.zeros(looks.real.shape, bool)
        out[both.source, place] = hidden
        blank = looks._replace(seen=looks.seen & ~out, log_rate=np.where(out, np.nan, looks.log_rate))
        wind = jnp.asarray(looks.log_wind)
        read = lambda seen, logs: (np.where(seen & out, np.exp(np.minimum(np.nan_to_num(np.asarray(logs)), CONFIG["most"])), 0.0)).sum(1) / out.sum(1)
        is_look = looks.real & ~out
        said, sights = [], []
        days = np.maximum.accumulate(np.where(looks.real, looks.days, -np.inf), 1)
        dense = blank._replace(days=days, real=np.ones_like(looks.real))
        for k in jax.random.split(jax.random.fold_in(key, h), CONFIG["draws"]):
            a, b = jax.random.split(k)
            _, s = histories(q, a, dense, is_look)
            seen, m = looked(q, b, s, wind)
            said.append(read(seen, m))
            sights.append((np.asarray(seen) & out).sum())
        said = np.array(said)
        # one plume in eight has no rate: it counts as the mean of those that the shown looks read
        usual = np.log(np.nanmean(show.rate))
        came = read(looks.seen, np.where(np.isfinite(looks.log_rate), looks.log_rate, usual))
        whole, share = simple(blank.seen, blank.log_rate, is_look, np.full(looks.real.shape, 1000 / looks.real.shape[1]))
        u = ((said < came).mean(0) + (said <= came).mean(0)) / 2
        seen_of += np.array([np.mean(sights), (looks.seen & out).sum(), out.sum()])
        rows.append(np.c_[came, said.mean(0), share, whole, (u >= ENDS[1]) & (u <= ENDS[2])])
    rows = np.concatenate(rows)
    again = rng.integers(0, len(rows), (CONFIG["redrawn"], len(rows)))
    came = rows[:, 0]
    out = dict(sources=len(rows), looks=len(table), came=float(came.mean()), seen=dict(told=float(seen_of[0] / seen_of[2]), came=float(seen_of[1] / seen_of[2])), held=float(rows[:, 4].mean()))
    for j, name in enumerate(("chain", "share", "whole"), 1):
        ratio = rows[again, j].sum(1) / came[again].sum(1)
        off = np.abs(rows[:, j] - came)
        out[name] = dict(times=[float(rows[:, j].sum() / came.sum()), *np.quantile(ratio, ENDS[1:])], off=float(off.mean()))
        out[name]["rank"] = float(np.corrcoef(np.argsort(np.argsort(rows[:, j])), np.argsort(np.argsort(came)))[0, 1])
    return out


if __name__ == "__main__":
    # two processes, one for each check
    with get_context("spawn").Pool(2) as pool:
        first, second = pool.apply_async(checked), pool.apply_async(hide)
        save("leak_checks", made=first.get(), hidden=second.get())
