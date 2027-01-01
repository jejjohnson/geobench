"""Tutorial 26.2: which passes are looks, how often a look misses or is fooled, and the
share of the time that the well leaks once all of it is in."""

import jax
import jax.numpy as jnp
import numpy as np
from counts import CONFIG as COUNTS, TAILS, bayes, save, well
from plant import HERE
from plumax.population import LogLogisticPOD, OverpassObservation
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import binom, norm
from watch import CONFIG as WATCH, is_plume

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
TONNE = 1000.0  # kg


def chance_to_see(rate, noise, hit, false):
    """The two numbers of the curve P(seen) = σ(β₀ + β₁ ln(rate / noise)) from leaks that we
    put in ourselves. Some of them are called a plume only by a false alarm."""
    x = np.log(rate / noise)

    def misfit(b):
        seen = false + (1 - false) * expit(b[0] + b[1] * x)
        return -np.where(hit, np.log(seen), np.log1p(-seen)).sum()

    return minimize(misfit, [0.0, 1.0], method="Nelder-Mead").x


def planted(record, false):
    """What the detector does with leaks of ours: how many it sees, by rate and by the
    noise of the picture, and how its reading compares."""
    number, rate, read = np.load(HERE / "fits/planted.npy").T.astype(float)
    number = number.astype(int)
    noise, usable = record["noise"][number], record["usable"][number]
    hit = is_plume(read, noise)
    rates = np.unique(rate)
    share = lambda which: [hit[which & (rate == r)].mean() for r in rates]
    edges = np.quantile(
        record["noise"][record["usable"]], np.linspace(0, 1, CONFIG["thirds"] + 1)
    )
    group = np.clip(np.searchsorted(edges, noise) - 1, 0, CONFIG["thirds"] - 1)
    curve = chance_to_see(rate[usable], noise[usable], hit[usable], false)
    large = usable & hit & (rate >= CONFIG["on_a_plume"])
    off = np.log(read[large] / rate[large])
    return dict(
        rates=rates,
        leaks=(usable & (rate == rates[0])).sum(),
        seen=share(usable),
        cloudy=share(~usable),
        by_noise=[share(usable & (group == g)) for g in range(CONFIG["thirds"])],
        curve=curve,
        half=np.exp(-curve[0] / curve[1]),
        bias=off.mean(),
        spread=off.std(),
    )


def observer(curve, spread, false, fooled):
    """plumax's link from "is it on, and how hard" to what one pass reports. The rates go in
    divided by the noise of the pass, since that is what the detector goes by."""
    pod = LogLogisticPOD(*curve)
    middle, wide = fooled
    return OverpassObservation(
        pod=lambda rate, noise: pod(rate / TONNE / noise),
        false_positive_rate=false,
        retrieval_log_sd=spread,
        false_positive_rate_density=lambda rate: (
            jnp.exp(-0.5 * ((jnp.log(rate) - middle) / wide) ** 2)
            / (rate * wide * np.sqrt(2 * np.pi))
        ),
    )


RATES = np.geomspace(*CONFIG["rates"][:2], int(CONFIG["rates"][2]))
CENTRES, WIDTHS = (
    np.linspace(*CONFIG[k][:2], int(CONFIG[k][2])) for k in ("centres", "widths")
)
SHARES = np.linspace(0, 1, CONFIG["shares"] + 2)[1:-1]
# how this site's rates are spread, for each centre and width: (centres · widths, rates)
SPREADS = norm.pdf(np.log(RATES), CENTRES[:, None, None], WIDTHS[:, None]).reshape(
    -1, len(RATES)
)
SPREADS /= SPREADS.sum(1, keepdims=True)


def hidden(model, noise, hit, reading):
    """What a record says about the share of looks with a leak, for any spread of its rates.
    Returns the chance of each share, that of each spread, and for each look the chance
    that the well leaked."""
    rate = np.where(hit, reading, np.nan) * TONNE
    log_p = np.asarray(
        model.log_obs_probs(
            RATES * TONNE, np.ones(len(hit), bool), hit, rate, {"noise": noise}
        )
    )
    off, on = np.exp(log_p[:, 0]), np.exp(log_p[:, 1:]) @ SPREADS.T
    both = SHARES[:, None, None] * on + (1 - SHARES[:, None, None]) * off[:, None]
    fits = np.log(both).sum(1)
    weight = np.exp(fits - logsumexp(fits))
    leaks = (weight[:, None] * SHARES[:, None, None] * on / both).sum((0, 2))
    return weight.sum(1), weight.sum(0), leaks


def ends(weight):
    """The range and the middle of a share."""
    return SHARES[np.searchsorted(weight.cumsum(), [TAILS[0], 0.5, TAILS[1]])]


def made(model, curve, spread, fooled, false, noises, spreads, rng):
    """Records with a share that we choose, and what each way of counting says."""
    c, out = CONFIG["trial"], []
    for looks in c["looks"]:
        for share in c["shares"]:
            got = []
            for _ in range(c["records"]):
                noise = rng.choice(noises, looks)
                on = rng.random(looks) < share
                rate = np.exp(rng.normal(*spreads, looks))
                real = on & (
                    rng.random(looks)
                    < expit(curve[0] + curve[1] * np.log(rate / noise))
                )
                wrong = ~real & (rng.random(looks) < false)
                reading = np.where(
                    real,
                    rate * np.exp(rng.normal(0, spread, looks)),
                    np.exp(rng.normal(*fooled, looks)) / TONNE,
                )
                hit = real | wrong
                low, high = bayes(hit.sum(), looks)
                weight, *_ = hidden(model, noise, hit, reading)
                got.append([low, hit.mean(), high, *ends(weight)])
            got = np.array(got)
            inside = lambda a: np.mean((got[:, a] <= share) & (share <= got[:, a + 2]))
            out.append(
                dict(
                    looks=looks,
                    share=share,
                    counted=dict(middle=np.median(got[:, 1]), holds=inside(0)),
                    hidden=dict(middle=np.median(got[:, 4]), holds=inside(3)),
                    width=np.median(got[:, 5] - got[:, 3]),
                )
            )
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    record = well()
    on, look, hit = (record[k] for k in ("leaking", "usable", "hit"))
    fools = is_plume(record["empty"], record["noise"][:, None])
    false = fools[look].mean()
    ours = planted(record, false)
    # a reading, corrected for what the detector takes off a torn plume
    true = lambda x: x / np.exp(ours["bias"])
    wrong = np.log(true(record["empty"][look][fools[look]]) * TONNE)
    fooled = (wrong.mean(), wrong.std())
    given = (ours["curve"], ours["spread"])
    these = on & look
    data = (record["noise"][these], hit[these], true(record["well"][these]))
    weight, spreads, leaks = hidden(observer(*given, false, fooled), *data)
    worse, *_ = hidden(observer(*given, CONFIG["worse"], fooled), *data)
    best = np.unravel_index(spreads.argmax(), (len(CENTRES), len(WIDTHS)))
    centre, wide = CENTRES[best[0]], WIDTHS[best[1]]
    k, n = hit[these].sum(), these.sum()
    sees = expit(
        ours["curve"][0]
        + ours["curve"][1] * np.log(RATES / record["noise"][these][:, None])
    )
    chance = (sees @ (spreads @ SPREADS)).mean()
    counted = lambda a, b: dict(k=a, n=b, share=a / b, range=bayes(a, b))
    eye = record["eye"]
    # what the counts alone say about the share and the chance to see a leak
    chances = np.linspace(0, 1, CONFIG["chances"] + 2)[1:-1]
    seen = SHARES[:, None] * chances
    both = seen + (1 - seen) * false
    alone = binom.pmf(k, n, both)
    save(
        "looks",
        dict(
            days=record["days"],
            leaking=on.astype(int),
            look=look.astype(int),
            hit=hit.astype(int),
            noise=record["noise"],
            reading=true(record["well"]),
            clouds=record["clouds"],
            eye=eye,
            usable=WATCH["usable"],
            line=WATCH["line"],
            planted=ours,
            false=dict(
                share=false,
                looks=look.sum(),
                places=fools.shape[1],
                by_place=fools[look].sum(0),
                at=record["places"],
            ),
            counts=dict(
                passes=counted(hit[on].sum(), on.sum()),
                looks=counted(k, n),
                off=counted((hit & look & ~on).sum(), (look & ~on).sum()),
                cloudy=counted((hit & on & ~look).sum(), (on & ~look).sum()),
            ),
            by_eye={
                v: dict(
                    passes=(on & (eye == v)).sum(),
                    looks=(these & (eye == v)).sum(),
                    hits=(these & hit & (eye == v)).sum(),
                )
                for v in "punx"
            },
            clouds_wrong=dict(
                cloudy_but_look=(these & (record["clouds"] > CONFIG["cloudy"])).sum(),
                clear_but_not=(on & ~look & (record["clouds"] < CONFIG["clear"])).sum(),
            ),
            chance=chance,
            simple=(k / n - false) / (chance * (1 - false)),
            well=dict(
                shares=SHARES,
                range=ends(weight),
                worse=ends(worse),
                centre=np.exp(centre),
                wide=wide,
                missed=leaks[~hit[these]].sum(),
                expected_false=hit[these].sum() - leaks[hit[these]].sum(),
            ),
            alone=dict(chances=chances, fits=alone / alone.max()),
            trial=made(
                observer(*given, false, fooled),
                *given,
                fooled,
                false,
                record["noise"][these],
                (centre, wide),
                rng,
            ),
            level=COUNTS["level"],
        ),
    )
