"""The numbers of tutorial 24.5: several leaks at once, and rates that can't be
negative."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from air import Footprints
from field import CELLS, NOISE, Field
from numpyro.infer import MCMC, NUTS, init_to_value
from plumax.lagrangian import linear_gaussian_inversion
from positive import one_step, repeated
from scipy.optimize import nnls
from which import footprint_matrix, save

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PRIOR, STEPS = CONFIG["prior"], CONFIG["steps"]
SIGMAS = float(dist.Normal().icdf(0.5 + CONFIG["promise"] / 2))


def draw_leaks(rng, field):
    """Some sites that leak, the others not at all   [kg/h]."""
    rates = np.zeros(len(field.sites))
    rule = CONFIG["leaks"]
    some = rng.choice(len(rates), rule["count"], replace=False)
    rates[some] = np.exp(rng.uniform(*np.log(rule["rates"]), rule["count"]))
    return rates


def like_lognormal():
    """The mean and the width of the log-normal guess for one site."""
    s2 = PRIOR["spread"] ** 2
    mean = PRIOR["middle"] * np.exp(s2 / 2)
    return mean, mean * np.sqrt(np.expm1(s2))


@jax.jit
def gaussian(matrix, y, mean, width):
    """Bell curves for the rates: plumax's linear solve."""
    count = matrix.shape[1]
    solved = linear_gaussian_inversion(
        matrix,
        y,
        prior_mean=jnp.full(count, mean),
        prior_cov=jnp.eye(count) * width**2,
        obs_variance=jnp.ones(len(y)),
    )
    return solved.mean, solved.std


def sampled(matrix, y, start, key):
    """The same question to NUTS: draws of the rates, which need no straight line."""
    square, product = matrix.T @ matrix, matrix.T @ y  # all that the picture says

    def model():
        with numpyro.plate("site", matrix.shape[1]):
            delta = numpyro.sample("delta", dist.Normal(0, PRIOR["spread"]))
        rates = PRIOR["middle"] * jnp.exp(delta)
        numpyro.factor("picture", product @ rates - 0.5 * rates @ square @ rates)

    rule = CONFIG["sampler"]
    first = jnp.log(start / PRIOR["middle"])
    kernel = NUTS(model, init_strategy=init_to_value(values=dict(delta=first)))
    mcmc = MCMC(
        kernel,
        num_warmup=rule["warmup"],
        num_samples=rule["draws"],
        num_chains=rule["chains"],
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(key)
    from numpyro.diagnostics import summary

    table = summary(mcmc.get_samples(group_by_chain=True))["delta"]
    return (
        PRIOR["middle"] * np.exp(np.asarray(mcmc.get_samples()["delta"])),
        float(table["r_hat"].max()),
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    field, wind = Field(), CONFIG["wind"]
    matrix = footprint_matrix(
        field.sites, np.radians(wind["toward"]), wind["speed"], Footprints()
    ).astype(float)
    full = matrix / NOISE  # noises for each kg/h
    # the picture says something about the rates only through Qᵀ y, one number a site
    turned, matrix = np.linalg.qr(full)
    rng = np.random.default_rng(CONFIG["seed"])
    edge = lambda q: (np.quantile(q, [0.1, 0.9], axis=0)).tolist()

    found = []
    for k in range(CONFIG["trials"]):
        true = draw_leaks(rng, field)
        picture = full @ true + rng.normal(size=len(full))
        y = turned.T @ picture
        straight, width = map(np.asarray, gaussian(matrix, y, *like_lognormal()))
        open_, far = map(np.asarray, gaussian(matrix, y, *CONFIG["wide"]))
        once = np.asarray(one_step(matrix, y, PRIOR["middle"], PRIOR["spread"]))
        again, cov, path = repeated(
            matrix,
            y,
            PRIOR["middle"],
            PRIOR["spread"],
            STEPS["count"],
            STEPS["largest"],
        )
        bar = np.sqrt(np.diag(cov))
        least = nnls(matrix, y)[0]
        leaks = true > 0
        answers = dict(
            bell=straight,
            wide=open_,
            widecut=np.maximum(open_, 0),
            cut=np.maximum(straight, 0),
            least=least,
            once=once,
            again=again,
        )
        one = dict(
            true=float(true.sum()),
            negative=int((open_ < 0).sum()),
            below=float(open_[open_ < 0].sum()),
            steps=len(path),
            **{
                n: dict(
                    total=float(q.sum()),
                    leaks=rms((q - true)[leaks]),
                    quiet=float(q[~leaks].sum()),
                )
                for n, q in answers.items()
            },
            held_bell=float(np.mean((np.abs(straight - true) < SIGMAS * width)[leaks])),
            held_wide=float(np.mean((np.abs(open_ - true) < SIGMAS * far)[leaks])),
            held_again=float(
                np.mean(
                    np.abs(np.log(again[leaks] / true[leaks])) < SIGMAS * bar[leaks]
                )
            ),
        )
        found.append(one)
        if k == 0:
            draws, rhat = sampled(
                matrix, y, again, jax.random.key(CONFIG["sampler"]["seed"])
            )
            shown = dict(
                true=true.tolist(),
                seen=(picture * NOISE).reshape(CELLS, CELLS).tolist(),
                wide=open_.tolist(),
                width=far.tolist(),
                once=once.tolist(),
                again=again.tolist(),
                bar=bar.tolist(),
                path=[p.tolist() for p in path],
                draws=dict(
                    mean=draws.mean(0).tolist(),
                    edges=edge(draws),
                    total=edge(draws.sum(1)),
                    total_mean=float(draws.sum(1).mean()),
                    r_hat=rhat,
                ),
            )
            y0 = y
    # one leak that is some times what we expected, seen almost without noise
    alone = matrix[:, [int(np.argmax((matrix**2).sum(0)))]]
    ratios = []
    for r in CONFIG["ratios"]:
        y1 = alone[:, 0] * PRIOR["middle"] * r * 1.0
        clear = alone * 100, y1 * 100
        ratios.append(
            dict(
                ratio=r,
                once=float(one_step(*clear, PRIOR["middle"], PRIOR["spread"])[0]),
                again=float(
                    repeated(
                        *clear,
                        PRIOR["middle"],
                        PRIOR["spread"],
                        STEPS["count"],
                        STEPS["largest"],
                    )[0][0]
                ),
            )
        )
    guesses = []
    for middle in CONFIG["middles"]:
        q = repeated(
            matrix, y0, middle, PRIOR["spread"], STEPS["count"], STEPS["largest"]
        )[0]
        quiet = np.array(shown["true"]) == 0
        guesses.append(
            dict(
                middle=middle,
                total=float(q.sum()),
                quiet=float(q[quiet].sum()),
                mean_total=float(
                    middle * np.exp(PRIOR["spread"] ** 2 / 2) * quiet.sum()
                ),
            )
        )
    save("positive", found=found, shown=shown, ratios=ratios, guesses=guesses)
    m = lambda f: float(np.median([f(o) for o in found]))
    print(
        "true",
        m(lambda o: o["true"]),
        "neg",
        m(lambda o: o["negative"]),
        m(lambda o: o["below"]),
        "steps",
        m(lambda o: o["steps"]),
    )
    for n in answers:
        print(
            n,
            {
                k: round(m(lambda o, n=n, k=k: o[n][k]))
                for k in ("total", "leaks", "quiet")
            },
            round(m(lambda o, n=n: o[n]["total"] / o["true"]), 2),
        )
    print(
        "wide",
        np.mean([o["held_wide"] for o in found]),
        "held",
        np.mean([o["held_bell"] for o in found]),
        np.mean([o["held_again"] for o in found]),
    )
    print(
        ratios,
        guesses,
        shown["draws"]["r_hat"],
        shown["draws"]["total"],
        shown["draws"]["total_mean"],
        sum(shown["true"]),
    )
