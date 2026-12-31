"""Tutorial 24.6: how much methane a source gave off, from a few looks that saw it or didn't, and what an empty look means. Writes `fits/leak.json`."""

import jax
import jax.numpy as jnp
import numpy as np
from cases import HERE, save, three
from chain import CONFIG as CHAIN
from chain import described, fitted, forecasts, loglik, logprior, log_shares, sources_of, spread, told
from drawing_lots import posterior
from leak import RATES, histories, many_histories, simple, total, with_hours
from looks import CONFIG as LOOKS
from looks import Panel, all_looks, panel

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)


def empties(q):
    """What looks that see nothing mean: off for now, on and not seen, or repaired for good. For each pace of repairs and each gap between two looks."""
    o = CONFIG["fixed"]
    n, before = o["empties"], o["looks_before"]
    K = before + n
    out = {}
    for name, gap in o["apart"].items():
        # the first looks are an hour apart in every case
        days = np.r_[np.arange(before), before - 1 + gap * np.arange(1, n + 1)] / 24
        seen = np.arange(K) < before
        looks = Panel(days[None], seen[None], np.full((1, K), np.nan), np.full((1, K), np.log(o["wind"] / LOOKS["reference_wind"])), np.ones((1, K), bool))
        see = np.asarray(told(q, looks).given)[0]
        chains = sources_of(q)
        share = np.exp(np.asarray(log_shares(q)))
        for gone in o["gone"]:
            steps = np.diff(days, prepend=0.0)
            state = share[:, None] * np.array([np.asarray(jax.tree.map(lambda a, k=k: a[k], chains).stationary_state_probs()) for k in range(len(share))])
            fixed, rows = 0.0, []
            for t in range(K):
                P = np.array([np.asarray(jax.tree.map(lambda a, k=k: a[k], chains).transition_matrix(steps[t])) for k in range(len(share))])
                stays = np.exp(-gone * steps[t])
                fixed = fixed + state.sum() * (1 - stays)
                state = np.einsum("ks,kst->kt", state, P) * stays * see[t]
                fixed = fixed * (0.0 if seen[t] else 1.0)
                whole = state.sum() + fixed
                state, fixed = state / whole, fixed / whole
                if t >= before - 1:
                    rows.append([float(state[:, 0].sum()), float(state[:, 1:].sum()), float(fixed)])
            out[f"{name} {gone:g}"] = rows
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    key = jax.random.key(CONFIG["seed"])
    table = all_looks()
    looks = panel(table)
    first, _ = fitted(looks, CHAIN["kinds"])
    draws, best, worth = posterior(lambda q: loglik(q, looks).sum() + logprior(q), first, rng)
    np.savez(HERE / "fits/leak_draws.npz", **draws)
    fine, is_look, hours = with_hours(looks, CONFIG["every"])
    take = rng.integers(0, len(draws["half"]), CONFIG["draws"])
    a, b = jax.random.split(key)
    kinds, states = many_histories(draws, take, a, fine, is_look)
    slow = int(np.argmax(described(best)["spell"]))
    mine = total(states, hours)
    whole, share = simple(looks.seen, looks.log_rate, looks.real, hours)
    # 35 kinds in place of two
    many = spread(best, looks)
    others = np.array([total(histories(many, k, fine, is_look)[1], hours) for k in jax.random.split(b, CONFIG["made_draws"])])
    n = looks.real.sum(1)
    pool = np.flatnonzero((n >= CONFIG["looks_shown"]) & ~(looks.seen & ~np.isfinite(looks.log_rate)).any(1))
    part = looks.seen.sum(1)[pool] / n[pool]
    pick = [int(pool[np.abs(part - s).argmin()]) for s in CONFIG["shown"]]
    even = np.arange(0, fine.days.shape[1])
    shown = []
    for i in pick:
        m = table[table.source == i]
        shown.append(
            dict(
                source=i,
                days=m.days.round(4).tolist(),
                when=[str(t)[:16] for t in m.when],
                seen=m.seen.astype(int).tolist(),
                rate=[None if np.isnan(r) else round(float(r), 1) for r in m.rate],
                wind=m.wind.round(1).tolist(),
                slow=float((kinds[:, i] == slow).mean()),
                time=fine.days[i].round(3).tolist(),
                on=(states[:, i] > 0).mean(0).round(3).tolist(),
                mean=np.asarray(RATES)[states[:, i]].mean(0).round(1).tolist(),
                few=states[:4, i].tolist(),
                on_share=three(((states[:, i] > 0) * hours[i]).sum(1) / hours[i].sum()),
                tonnes=three(mine[:, i]),
                average=float(mine[:, i].mean()),
                draws=mine[:, i].round(2).tolist(),
                many=three(others[:, i]),
                whole=float(whole[i]),
                share=float(share[i]),
            )
        )
    order = np.argsort(-mine.mean(0))
    save(
        "leak",
        worth=worth,
        days=float(hours[0].sum() / 24),
        rates=np.asarray(RATES).tolist(),
        shown=shown,
        basin=dict(chain=three(mine.sum(1)), many=three(others.sum(1)), whole=float(whole.sum()), share=float(share.sum())),
        sources=dict(
            looks=n.tolist(), seen=looks.seen.sum(1).tolist(), tonnes=three(mine), average=mine.mean(0).round(2).tolist(), share=share.round(2).tolist(), whole=whole.round(2).tolist()
        ),
        half_from=int(np.searchsorted(np.cumsum(mine.mean(0)[order]) / mine.mean(0).sum(), 0.5) + 1),
        empties=empties(best),
        kinds={k: np.asarray(v).tolist() for k, v in described(best).items()} | dict(share=np.exp(np.asarray(log_shares(best))).tolist()),
    )
