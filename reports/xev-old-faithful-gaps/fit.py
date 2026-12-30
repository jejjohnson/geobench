"""Six laws for the gaps, their scores on hidden days, and what each says about the next eruption. Writes `fits/fit.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from gaps import (
    ENDS,
    HERE,
    LAWS,
    eruptions,
    gap_quantiles,
    law_of,
    model,
    survival,
)
from numpyro.infer import MCMC, NUTS
from scipy.special import logsumexp

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
AFTER = {"short": False, "long": True}


def folds(table):
    """The three days that each gap belongs to. The last eruption is just after the end of the last day."""
    fold = (table.day // CONFIG["days"]).to_numpy(int)
    return np.minimum(fold, round(table.day.iloc[-1] / CONFIG["days"]) - 1)


def fit_law(name, table):
    """Draws of the parameters: a column for the whole record, then one for each fold that is hidden."""
    fold = folds(table)
    weights = np.stack([np.ones(len(fold)), *(fold != k for k in np.unique(fold))])
    run = MCMC(
        NUTS(model),
        num_warmup=CONFIG["warmup"],
        num_samples=CONFIG["draws"],
        num_chains=CONFIG["chains"],
        chain_method="vectorized",
        progress_bar=False,
    )
    gap, before = (
        jnp.asarray(table.gap.to_numpy()),
        jnp.asarray(table.before.to_numpy()),
    )
    key = jax.random.PRNGKey(CONFIG["seed"])
    run.run(key, name, gap, before, jnp.asarray(weights, float))
    return run.get_samples()


def thin(draws):
    step = CONFIG["draws"] * CONFIG["chains"] // CONFIG["kept"]
    return {k: v[::step] for k, v in draws.items()}


def predictive(name, draws):
    """The survival curve with the parameters averaged out, after a short and after a long eruption."""
    return {k: survival(name, thin(draws), b).mean(0) for k, b in AFTER.items()}


def triple(values):
    return np.quantile(values, ENDS).tolist()


def hidden(name, table, fits):
    """Log-density of each gap and whether the 90 % range held it, from a fit to the other days."""
    fold = folds(table)
    gap, before = table.gap.to_numpy(), table.before.to_numpy()
    score, inside, wide = np.zeros((3, len(gap)))
    for k in np.unique(fold):
        draws, out = {q: v[:, k + 1] for q, v in fits.items()}, fold == k
        logs = jax.vmap(lambda p, o=out: law_of(name, p, before[o]).log_prob(gap[o]))(
            draws
        )
        score[out] = logsumexp(logs, axis=0) - np.log(len(logs))
        curves = predictive(name, draws)
        for word, long in AFTER.items():
            low, high = gap_quantiles(curves[word], ENDS[1:])
            these = out & (before == long)
            inside[these] = (gap[these] >= low) & (gap[these] <= high)
            wide[these] = high - low
    return dict(
        total=float(score.sum()),
        inside=float(inside.mean()),
        width=float(wide.mean()),
        folds=[float(score[fold == k].sum()) for k in np.unique(fold)],
    )


def next_one(name, draws):
    """After so many quiet minutes: the wait that is left, and the chance of an eruption soon."""
    out = {}
    for word, long in AFTER.items():
        curves = np.asarray(survival(name, thin(draws), long))
        mean, soon = curves.mean(0), CONFIG["soon"]
        rows = range(CONFIG["until"] + 1)
        left = [gap_quantiles(np.minimum(mean / mean[t], 1), ENDS) - t for t in rows]
        chance = [
            1 - curves[:, t + soon] / np.maximum(curves[:, t], 1e-300) for t in rows
        ]
        out[word] = dict(
            left=np.array(left).tolist(),
            alive=mean[: CONFIG["until"] + 1].tolist(),
            soon=[(1 - mean[t + soon] / mean[t]).item() for t in rows],
            soon_range=[triple(c)[1:] for c in chance],
        )
    return out if name == "last" else out["short"]


def density(name, draws):
    """The density of a gap at each minute, after a short and after a long eruption."""
    at = jnp.arange(1.0, CONFIG["until"] + 1)
    out = {
        k: jax.vmap(lambda p, b=b: jnp.exp(law_of(name, p, b).log_prob(at)))(
            thin(draws)
        )
        .mean(0)
        .tolist()
        for k, b in AFTER.items()
    }
    return out if name == "last" else out["short"]


def counted(gap):
    """Variance over mean of the eruptions in windows of some hours, and how a gap goes with the next one."""
    time = np.cumsum(gap) / 60
    edges = np.arange(0, time[-1], CONFIG["window"])
    count = np.histogram(time, edges)[0]
    return count.var(ddof=1) / count.mean(), np.corrcoef(gap[1:], gap[:-1])[0, 1]


def made(name, draws, table, rng):
    """Records of the same number of gaps, each with its own parameters: the spread of their counts, and their memory."""
    n, records = len(table), CONFIG["simulated"]
    pick = rng.integers(len(next(iter(draws.values()))), size=records)
    p = {k: jnp.asarray(np.asarray(v)[pick])[:, None] for k, v in draws.items()}
    keys = jax.random.split(jax.random.PRNGKey(CONFIG["seed"] + 100), 2)
    if name == "last":
        # the kind of each eruption depends on the one before
        after = {b: table.long[table.before == b] for b in (False, True)}
        chance = {
            b: rng.beta(1 + v.sum(), 1 + (~v).sum(), records) for b, v in after.items()
        }
        long = np.zeros((records, n + 1), bool)
        long[:, 0] = table.before.iloc[0]
        for i in range(n):
            q = np.where(long[:, i], chance[True], chance[False])
            long[:, i + 1] = rng.random(records) < q
        both = [
            law_of(name, p, b).sample(k, (n,))[..., 0].T
            for b, k in zip((False, True), keys, strict=True)
        ]
        gaps = np.where(long[:, :-1], both[1], both[0])
    else:
        gaps = np.asarray(law_of(name, p, False).sample(keys[0], (n,)))
        gaps = gaps.reshape(n, records).T
    found = np.array([counted(g) for g in gaps])
    return dict(spread=triple(found[:, 0]), memory=triple(found[:, 1]))


if __name__ == "__main__":
    table, rng = eruptions(), np.random.default_rng(CONFIG["seed"])
    gap = table.gap.to_numpy()
    laws = {}
    for name in LAWS:
        fits = fit_law(name, table)
        draws = {k: v[:, 0] for k, v in fits.items()}
        laws[name] = dict(
            numbers=len(draws),
            draws={k: triple(v) for k, v in draws.items()},
            hidden=hidden(name, table, fits),
            next=next_one(name, draws),
            density=density(name, draws),
            made=made(name, draws, table, rng),
        )
        print(name, laws[name]["draws"], laws[name]["hidden"], laws[name]["made"])
        print(
            {
                t: np.round(
                    [
                        (v["left"][t], v["soon"][t]) if "left" in v else 0
                        for v in (
                            [laws[name]["next"]]
                            if name != "last"
                            else laws[name]["next"].values()
                        )
                    ][0][0],
                    1,
                ).tolist()
                for t in CONFIG["quiet"]
            }
        )
    spread, memory = counted(gap)
    kinds = {
        word: dict(
            gaps=int((table.before == b).sum()),
            mean=float(gap[table.before == b].mean()),
            sd=float(gap[table.before == b].std(ddof=1)),
            then_long=float(table.long[table.before == b].mean()),
        )
        for word, b in AFTER.items()
    }
    out = dict(
        gaps=len(gap),
        mean=float(gap.mean()),
        sd=float(gap.std(ddof=1)),
        ends=[float(gap.min()), float(gap.max())],
        # somebody who arrives at any time is more likely to do so in a long gap
        arrive=float((gap**2).sum() / 2 / gap.sum()),
        spread=float(spread),
        memory=float(memory),
        kinds=kinds,
        laws=laws,
    )
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "laws"})
