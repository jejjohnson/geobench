"""The fits of tutorial 19.2: sizes that change from flight to flight, and what moves them.

pixi run dvc repro reports/xev-permian-marks/dvc.yaml:fit_moving_marks
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from jax.scipy.special import log_ndtr, ndtr
from numpyro.infer import MCMC, NUTS, init_to_median
from plumes import CONFIG as PLUMES, HERE, RAW, windy_flights
from scipy import stats

from geobench.kb.backends.numpy.costs import ordinary_least_squares
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KEPT = PLUMES["kept"]
RANGE = [0.05, 0.5, 0.95]


def moving(logs, columns, flight, hidden=None):
    """log m ~ N(level + slopes · columns + the flight's own level, spread²).

    `hidden` marks plumes that aren't fitted. The flights' own levels are integrated out.
    """
    p = CONFIG["priors"]
    level = numpyro.sample("level", dist.Normal(*p["level"]))
    with numpyro.plate("columns", columns.shape[1]):
        slope = numpyro.sample("slope", dist.Normal(*p["slope"]))
    sd = jnp.exp(numpyro.sample("log_spread", dist.Normal(*p["log_spread"])))
    tau = jnp.exp(numpyro.sample("log_between", dist.Normal(*p["log_between"])))
    use = jnp.ones(len(logs)) if hidden is None else 1.0 - hidden
    miss = logs - level - columns @ slope
    F = int(flight.max()) + 1

    def of(values):
        return jnp.zeros(F).at[flight].add(use * values)

    n, total, square = of(jnp.ones(len(logs))), of(miss), of(miss**2)
    wide = sd**2 + n * tau**2
    loglik = -0.5 * (
        n * jnp.log(2 * jnp.pi)
        + (n - 1) * 2 * jnp.log(sd)
        + jnp.log(wide)
        + (square - tau**2 * total**2 / wide) / sd**2
    )
    numpyro.factor("sizes", jnp.where(n > 0, loglik, 0.0).sum())


def seen_model(logs, wind, counts, hours, flight_wind):
    """One law for all leaks. The wind decides which of them are seen, and so how many."""
    q = {k: numpyro.sample(k, dist.Normal(*v)) for k, v in CONFIG["seen"].items()}
    sd, blur = jnp.exp(q["log_sd"]), jnp.exp(q["log_blur"])

    def share(w):  # of all leaks, in a wind w
        return (q["mu"] - q["log_half"] - jnp.log(w)) / jnp.hypot(sd, blur)

    seen = log_ndtr((logs - q["log_half"] - jnp.log(wind)) / blur)
    sizes = dist.Normal(q["mu"], sd).log_prob(logs) + seen - log_ndtr(share(wind))
    numpyro.factor("how large", sizes.sum())
    expected = hours * jnp.exp(q["log_all"]) * ndtr(share(flight_wind))
    alike = jnp.exp(q["log_alike"])
    counted = dist.GammaPoisson(alike, alike / expected).log_prob(counts)
    numpyro.factor("how many", counted.sum())


def seen_at(draws, winds):
    """The share of all leaks that is seen in each wind, and the median of what is seen."""
    sd, blur = np.exp(draws["log_sd"]), np.exp(draws["log_blur"])
    half = draws["log_half"] + np.log(np.asarray(winds))[:, None]
    share = stats.norm.cdf((draws["mu"] - half) / np.hypot(sd, blur))
    grid = np.linspace(*CONFIG["grids"]["median"])  # of log m
    median = np.empty_like(share)
    for i, at in enumerate(half):
        law = stats.norm.logpdf(grid[:, None], draws["mu"], sd)
        up = np.exp(law + stats.norm.logcdf((grid[:, None] - at) / blur)).cumsum(0)
        median[i] = np.exp(grid[(up < 0.5 * up[-1]).sum(0)])
    return share.T, median.T


def seen_pace(draws, winds, least):
    """What one law of leaks expects an hour in each wind: plumes above `least`, and the sum."""
    sd, blur = np.exp(draws["log_sd"]), np.exp(draws["log_blur"])
    grid = np.linspace(*CONFIG["grids"]["sum"])[:, None]  # of log m
    step = grid[1, 0] - grid[0, 0]
    leaks = np.exp(draws["log_all"]) * stats.norm.pdf(grid, draws["mu"], sd) * step
    large, total = [], []
    for w in winds:
        chance = stats.norm.cdf((grid - draws["log_half"] - np.log(w)) / blur)
        large.append((leaks * chance * (grid > np.log(least))).sum(0))
        total.append((leaks * chance * np.exp(grid)).sum(0))
    return np.array(large).T, np.array(total).T


def lost_plumes(calm, strong):
    """Plumes that the authors kept, and the share without a rate, in calm and strong wind."""
    paths = sorted((RAW / "permian_looks").glob("plume_download_*.csv"))
    table = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates("plume_id")
    table = table[table.status.isin(KEPT)]
    flight, no = table.plume_id.str[:11], table.emission_auto.isna()
    share = [float(no[flight.isin(names)].mean()) for names in (calm, strong)]
    return dict(kept=len(table), without=int(no.sum()), share=share)


def sampled(model, *data):
    o = CONFIG["nuts"]
    chain = MCMC(
        NUTS(model, target_accept_prob=o["accept"], init_strategy=init_to_median),
        num_warmup=o["warmup"],
        num_samples=o["draws"],
        num_chains=o["chains"],
        chain_method="vectorized",
        progress_bar=False,
    )
    chain.run(
        jax.random.key(o["seed"]), *data, extra_fields=("diverging", "potential_energy")
    )
    draws = {k: np.asarray(v) for k, v in chain.get_samples().items()}
    grouped = chain.get_samples(group_by_chain=True)
    rhat = max(
        float(np.max(numpyro.diagnostics.split_gelman_rubin(np.asarray(v))))
        for v in grouped.values()
    )
    bad = int(chain.get_extra_fields()["diverging"].sum())
    print(f"{model.__name__}: R-hat {rhat:.3f}, {bad} divergent")
    return draws


def ends(values):
    return np.quantile(values, RANGE, axis=0).round(5).T.tolist()


def hidden_flights(logs, flight, designs):
    """The log-density of every plume, from a line fitted to the other flights."""
    out = {name: np.zeros(len(logs)) for name in designs}
    for j in np.unique(flight):
        b = flight == j
        for name, X in designs.items():
            beta = ordinary_least_squares(X[~b], logs[~b])
            spread = (logs[~b] - X[~b] @ beta).std()
            out[name][b] = stats.norm.logpdf(logs[b], X[b] @ beta, spread)
    return out


def seen_hidden(logs, wind, flight):
    """The same from one law of leaks seen through the wind, by its sizes alone."""
    prior = {k: v for k, v in CONFIG["seen"].items() if "a" != k[4:5]}
    names = ("mu", "log_sd", "log_half", "log_blur")
    newton = CONFIG["newton"]["seen"]
    middle, width = (np.array([prior[k][i] for k in names]) for i in (0, 1))

    def logp(q):
        sd, blur = jnp.exp(q[1]), jnp.exp(q[3])
        shift = q[2] + jnp.log(wind)
        return (
            dist.Normal(q[0], sd).log_prob(logs)
            + log_ndtr((logs - shift) / blur)
            - log_ndtr((q[0] - shift) / jnp.hypot(sd, blur))
        )

    @jax.jit
    def fitted(use):
        def loss(q):
            return -(use * logp(q)).sum() + 0.5 * (((q - middle) / width) ** 2).sum()

        def step(q, _):  # Newton, held back where the surface is flat
            g, H = jax.grad(loss)(q), jax.hessian(loss)(q)
            v, U = jnp.linalg.eigh(H)
            full = -U @ ((U.T @ g) / jnp.maximum(jnp.abs(v), newton["flattest"]))
            sizes = 0.5 ** jnp.arange(float(newton["halvings"]))
            tried = jax.vmap(lambda a: loss(q + a * full))(sizes)
            best = jnp.nanargmin(tried)
            return jnp.where(tried[best] < loss(q), q + sizes[best] * full, q), None

        return jax.lax.scan(step, jnp.asarray(middle), None, length=newton["steps"])[0]

    out = np.zeros(len(logs))
    for j in np.unique(flight):
        b = flight == j
        out[b] = np.asarray(logp(fitted(jnp.asarray(~b, float))))[b]
    return out


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    plumes, strips = windy_flights()
    rate, wind = plumes.rate.to_numpy(), plumes.wind.to_numpy()
    logs, blow, flight = np.log(rate), np.log(wind), plumes.flight_id.to_numpy()
    F = flight.max() + 1
    counts = np.bincount(flight)
    hours = strips.groupby("flight_id").hours.sum().to_numpy()
    of_flight = np.array([blow[flight == j].mean() for j in range(F)])
    weeks = (
        (plumes.began - plumes.began.min()).dt.total_seconds().to_numpy() / 86400 / 7
    )
    middle_wind = blow.mean()
    shift = blow - middle_wind

    fits = {}
    for name, columns in (
        ("nothing", np.zeros((len(logs), 1))),
        ("weeks", np.c_[weeks - weeks.mean()]),
        ("wind", np.c_[shift]),
        ("both", np.c_[shift, weeks - weeks.mean()]),
    ):
        draws = sampled(moving, jnp.asarray(logs), jnp.asarray(columns), flight)
        fits[name] = dict(
            level=ends(draws["level"]),
            slope=ends(draws["slope"]),
            spread=ends(np.exp(draws["log_spread"])),
            between=ends(np.exp(draws["log_between"])),
        )

    seen = sampled(
        seen_model,
        jnp.asarray(logs),
        jnp.asarray(wind),
        jnp.asarray(counts),
        jnp.asarray(hours),
        jnp.asarray(np.exp(of_flight)),
    )
    share, median = seen_at(seen, CONFIG["winds"])
    large, total = seen_pace(seen, CONFIG["winds"], CONFIG["above"][1])
    twice = np.log(CONFIG["winds"][-1] / CONFIG["winds"][0])
    names = strips.groupby("flight_id").flight.first()
    low, high = CONFIG["halves"]
    usual = np.array([np.median(wind[flight == j]) for j in range(F)])

    one = np.ones(len(logs))
    logp = hidden_flights(
        logs,
        flight,
        {
            "nothing": np.c_[one],
            "weeks": np.c_[one, weeks],
            "wind": np.c_[one, blow],
            "both": np.c_[one, blow, weeks],
        },
    )
    logp["seen"] = seen_hidden(jnp.asarray(logs), jnp.asarray(wind), flight)
    again = rng.integers(0, F, (CONFIG["redrawn"], F))

    def gain(name, over):
        by = np.bincount(flight, logp[name] - logp[over])
        drawn = by[again].sum(1) / counts[again].sum(1)
        return [float(by.sum() / len(logs)), *np.quantile(drawn, [0.05, 0.95])]

    # how often plumes above a size come, against the wind
    X = np.c_[np.ones(F), of_flight]

    def often(number, H, X):
        """The slope of a Poisson regression, by Newton steps."""
        newton = CONFIG["newton"]["often"]
        b = np.array([np.log(number.sum() / H.sum()), 0.0])
        for _ in range(newton["steps"]):
            m = H * np.exp(X @ b)
            step = np.linalg.solve(
                X.T @ (X * m[:, None]) + newton["ridge"] * np.eye(2), X.T @ (number - m)
            )
            b = b + np.clip(step, -newton["longest"], newton["longest"])
        return b[1]

    pace = {}
    for least in (0, *CONFIG["above"]):
        number = np.bincount(flight, rate > least, minlength=F)
        drawn = [
            often(number[a], hours[a], X[a]) for a in again[: CONFIG["redrawn_paces"]]
        ]
        pace[least] = dict(
            slope=float(often(number, hours, X)),
            range=np.quantile(drawn, [0.05, 0.95]).tolist(),
            pace=(number / hours).tolist(),
        )
    small = np.bincount(flight, rate <= CONFIG["above"][0], minlength=F)
    sums = np.bincount(flight, rate) / hours
    line = stats.linregress(of_flight, np.log(sums))
    drawn = [
        np.polyfit(of_flight[a], np.log(sums[a]), 1)[0]
        for a in again
        if len(set(a)) > 2
    ]
    off = np.log1p(CONFIG["windy_error"])
    fit = dict(
        plumes=len(logs),
        strips=len(strips),
        flights=F,
        hours=hours.tolist(),
        counts=counts.tolist(),
        middle_wind=float(np.exp(middle_wind)),
        wind=usual.tolist(),
        median=[float(np.median(rate[flight == j])) for j in range(F)],
        when=[str(plumes.began[flight == j].iloc[0].date()) for j in range(F)],
        fits=fits,
        seen={
            k: ends(seen[k])
            for k in ("mu", "log_sd", "log_half", "log_blur", "log_all")
        }
        | dict(
            share=ends(share),
            median=ends(median),
            large=ends(large),
            sum=ends(total),
            # how the sum goes with the wind, to compare with `sum_slope`
            sum_slope=ends(np.log(total[:, -1] / total[:, 0]) / twice),
        ),
        lost=lost_plumes(names[usual < low], names[usual > high]),
        # by how much the share falls from the lightest of these winds to the strongest
        fewer=ends(share[:, 0] / share[:, -1]),
        gains={k: gain(k, "nothing") for k in logp if k != "nothing"},
        seen_over_wind=gain("seen", "wind"),
        quantiles={
            q: float(
                np.polyfit(
                    of_flight,
                    [np.quantile(logs[flight == j], q) for j in range(F)],
                    1,
                )[0]
            )
            for q in CONFIG["quantiles"]
        },
        pace=pace,
        small=(small / hours).tolist(),
        sums=sums.tolist(),
        sum_slope=[float(line.slope), *np.quantile(drawn, [0.05, 0.95])],
        # the slope that errors of the wind make by themselves
        from_errors=float(off**2 / of_flight.var()),
    )
    (HERE / "fits/moving_marks.json").write_text(json.dumps(fit, default=float))
    for k, v in fit.items():
        print(k, v)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
