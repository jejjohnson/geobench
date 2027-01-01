"""The numbers of 20.3: every rate, wind and place that fits a picture, and how often the
bars hold."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from balance import (
    LEARN,
    MADE,
    SOURCE,
    Ground,
    Plumes,
    beside,
    leaks,
    line,
    readings,
    spread,
)
from fit_cut import CONFIG as CUT, blowout
from fit_mask import CONFIG as MASK, station
from inversion import (
    HOUR,
    REPORTS,
    STRAIGHT,
    best_fit,
    cells,
    first_guess,
    reader_of,
    real,
    save,
)
from numpyro.diagnostics import summary
from sampling import CONFIG as SAMPLING, NOISES, begin, sampler
from scipy.ndimage import binary_dilation
from winds import CONFIG as WINDS, bar_of, fitted, learned, line_of, told_winds

from geobench.scores.calibration import share_inside
from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PARTS = 4
WIND = MADE["shown"]["station"]["wind"]


def draws(mcmc, seed, start, *given):
    """Draws of the sampler for one picture, and how well the chains agree."""
    mcmc.run(
        jax.random.PRNGKey(seed), *given, extra_fields=("diverging",), init_params=start
    )
    by_chain = mcmc.get_samples(group_by_chain=True)
    checks = summary({k: by_chain[k] for k in ("z", "wind")})
    found = {k: np.array(v) for k, v in mcmc.get_samples().items()}
    found["r_hat"] = max(float(np.max(c["r_hat"])) for c in checks.values())
    found["lost"] = int(mcmc.get_extra_fields()["diverging"].sum())
    return found


def part(number, k):
    """Every fourth of some test plumes, sampled with each noise: the middle and the
    bar of ln(Q / U), and the ends of the bar of the rate that should hold 8 of 10."""
    ground = Ground()
    plumes, reader = Plumes(ground.unit), reader_of(ground)
    some = np.flatnonzero(~LEARN)[: CONFIG["sampled"]][number::PARTS]
    winds, out = told_winds(plumes.wind), {n: [] for n in NOISES}
    runs, best = {n: sampler(n) for n in NOISES}, fitted()["z"]
    for i, (_, reading) in enumerate(readings(plumes, ground, leaks())):
        if i not in some:
            continue
        picture = jnp.array(cells(reading))
        for n, mcmc in runs.items():
            given = reader, picture, winds[i], WINDS["error"], jnp.array(k)
            start = begin(n, best[i], winds[i])
            found = draws(mcmc, SAMPLING["seed"] + i, start, *given)
            lines = np.log(line_of(found["z"]))
            ends = np.quantile(found["rate"], [0.1, 0.5, 0.9]).tolist()
            out[n].append(
                dict(
                    plume=i,
                    line=float(lines.mean()),
                    bar=float(lines.std()),
                    rate=ends,
                    r_hat=found["r_hat"],
                    lost=found["lost"],
                )
            )
    return dict(number=number, of=out)


def held(off, bar):
    """How often a bar around the middle holds the truth, for each level."""
    return share_inside(off / bar, CONFIG["levels"]).tolist()


def cover(plumes, rates, k, own):
    """How often the bars of the plumes that no wind was fitted to hold, from the
    slopes at the best fit: with the picture's own bar, and with the chain's error."""
    f, test = fitted(), ~LEARN
    bar = bar_of(f["bars"])[test]
    lines, winds = np.log(line_of(f["z"]) * HOUR), told_winds(plumes.wind)
    effective = lambda wind: np.log(line(k, wind))
    true = np.log(rates)
    known = (lines + effective(plumes.wind) - true)[test]
    told = (lines + effective(winds) - true)[test]
    slope = (k[0] * winds / line(k, winds))[test] * WINDS["error"]
    return dict(
        picture=held(known, bar),
        picture_own=held(known, np.hypot(bar, own)),
        wind=held(told, np.hypot(bar, slope)),
        all=held(told, np.sqrt(bar**2 + own**2 + slope**2)),
        bar=float(np.median(bar)),
        total=float(np.median(np.sqrt(bar**2 + own**2 + slope**2))),
        scatter=float(told.std()),
    )


def compare(found, plumes, rates, k):
    """The sampled plumes: Q over the truth for each noise with the true wind, how far
    the sampler is from the slopes at the best fit, and how often its bars hold."""
    out, f = {}, fitted()
    for n in NOISES:
        some = sorted((p for m in found for p in m["of"][n]), key=lambda p: p["plume"])
        at = np.array([p["plume"] for p in some])
        lines = np.array([p["line"] for p in some])
        speed = line(k, plumes.wind[at])
        ends = np.array([p["rate"] for p in some])
        out[n] = dict(
            ratio=spread(np.exp(lines) * speed * HOUR / rates[at]),
            held=float(((ends[:, 0] < rates[at]) & (rates[at] < ends[:, 2])).mean()),
            bar=float(np.median([p["bar"] for p in some])),
            apart=sum(p["r_hat"] > CONFIG["disagree"] for p in some),
            lost=sum(p["lost"] for p in some),
            rates=rates[at].tolist(),
            lines=(np.exp(lines) * speed * HOUR).tolist(),
        )
        if n == "normal":
            away = lines - np.log(line_of(f["z"][at]))
            ratio = np.array([p["bar"] for p in some]) / bar_of(f["bars"][at])
            out[n]["slopes"] = dict(
                middle=float(np.abs(away).max()),
                bar=np.quantile(ratio, [0, 0.5, 1]).tolist(),
            )
    return out


def lumps(left):
    """How much the leftover goes up and down along the plume: the spread of its sum
    over each column."""
    return np.asarray(left).sum(-2).std(-1)


def check(reader, picture, found, noise, rng):
    """Leftovers that the model makes up for some draws, against the one that we see."""
    some = rng.choice(len(found["z"]), CONFIG["replicas"])
    z = jnp.pad(
        jnp.array(found["z"][some]), ((0, 0), (0, len(STRAIGHT) - found["z"].shape[1]))
    )
    model = jax.vmap(lambda one: reader.picture(real(one)))(z)
    shape = model.shape
    if noise == "normal":
        sd = np.sqrt(np.array(reader.ground) + found["own"][some, None, None] ** 2)
        made = jax.vmap(unwave)(jnp.array(sd * rng.normal(size=shape)))
    else:
        made = found["scale"][some, None, None] * rng.standard_t(
            SAMPLING["freedom"], size=shape
        )
    return dict(
        made=lumps(made).tolist(),
        seen=lumps(np.array(picture) - np.array(model)).tolist(),
    )


def unwave(numbers):
    """The picture behind a sum of waves."""
    return jax.scipy.fft.idctn(numbers, norm="ortho")


def told(found):
    """The draws of one picture that the figures show."""
    t = np.array(
        jax.vmap(lambda z: real(jnp.r_[z, jnp.zeros(len(STRAIGHT) - len(z))]))(
            jnp.array(found["z"])
        )
    )
    return dict(
        rate=found["rate"].tolist(),
        wind=found["wind"].tolist(),
        line=(np.exp(t[:, 0]) * HOUR).tolist(),
        turn=np.degrees(t[:, 1]).tolist(),
        along=t[:, 2].tolist(),
        aside=t[:, 3].tolist(),
        noise=found.get("own", found.get("scale")).tolist(),
        r_hat=found["r_hat"],
        lost=found["lost"],
    )


def first(reader, reading, ground):
    """The best fit of 20.1 to a reading, where the chains start."""
    picture = jnp.array(cells(reading))
    return best_fit(reader, picture, first_guess(reading, ground), STRAIGHT)[0]


def roof(ground, plumes, reader, runs, k):
    """The leak of the station before and after a roof shows up as gas."""
    one = CONFIG["roof"]
    _, reading = station(ground, plumes)
    clean = jnp.array(cells(reading))
    odd = clean.at[one["row"], one["column"]].add(one["reading"])
    out, z = {}, first(reader, reading, ground)
    for n, mcmc in runs.items():
        for name, picture in (("clean", clean), ("odd", odd)):
            given = reader, picture, WIND, WINDS["error"], jnp.array(k)
            found = draws(mcmc, SAMPLING["seed"], begin(n, z, WIND), *given)
            lines = line_of(found["z"]) * HOUR
            out[f"{n}_{name}"] = dict(
                half=float(np.median(lines)),
                likely=np.quantile(lines, [0.1, 0.9]).tolist(),
            )
    return dict(of=out, picture=np.array(odd).tolist(), rate=MASK["station"]["rate"])


def window(ground, p):
    """The reading around a published leak, where the leak sits as in the simulated
    pictures. Other published plumes are replaced by clean ground."""
    mine = ground.outline & beside(ground.outline, (p["row"], p["column"]))
    mine = binary_dilation(mine, iterations=CONFIG["grow"])
    picture = np.where(mine | ~ground.outline, ground.reading, ground.empty)
    rows, columns = (
        slice(p[n] - s, p[n] - s + c)
        for n, s, c in zip(("row", "column"), SOURCE, MADE["cells"], strict=True)
    )
    return picture[rows, columns]


def published(ground, reader, mcmc, k, own, rng):
    """The published plumes that lie alone, with their wind and its error."""
    plumes = json.loads((REPORTS / "ftm-mass-balance/fits/published.json").read_text())
    out = []
    for p in plumes:
        if p["name"] not in CONFIG["real"]:
            continue
        reading = window(ground, p)
        picture = jnp.array(cells(reading))
        error = p["wind_spread"] / p["wind"]
        given = reader, picture, p["wind"], error, jnp.array(k)
        z = first(reader, reading, ground)
        start = begin("normal", z, p["wind"])
        found = draws(mcmc, SAMPLING["seed"], start, *given)
        rate = found["rate"] * np.exp(own * rng.normal(size=len(found["rate"])))
        out.append(
            {n: p[n] for n in ("name", "rate", "spread", "wind")}
            | dict(
                half=float(np.median(rate)),
                likely=np.quantile(rate, [0.1, 0.9]).tolist(),
                turn=float(np.degrees(real(z)[1])),
                best=float(line_of(z) * line(k, p["wind"]) * HOUR),
                sampled=float(np.median(found["rate"])),
                r_hat=found["r_hat"],
                reading=np.array(picture).tolist(),
                model=np.array(reader.picture(real(z))).tolist(),
            )
        )
    return out


if __name__ == "__main__":
    ground = Ground()
    plumes, reader, rates = Plumes(ground.unit), reader_of(ground), leaks()
    k, own = learned(plumes.wind, rates)
    found = run_jobs(part, [(n, k.tolist()) for n in range(PARTS)])
    rng = np.random.default_rng(SAMPLING["seed"])
    runs = {n: sampler(n) for n in NOISES}
    reading = blowout(ground, plumes)
    picture = jnp.array(cells(reading))
    blown, z = {}, first(reader, reading, ground)
    for n, mcmc in runs.items():
        given = reader, picture, WIND, WINDS["error"], jnp.array(k)
        one = draws(mcmc, SAMPLING["seed"], begin(n, z, WIND), *given)
        blown[n] = told(one) | dict(check=check(reader, picture, one, n, rng))
    normal = np.array(blown["normal"]["rate"])
    blown["own"] = (normal * np.exp(own * rng.normal(size=len(normal)))).tolist()
    rows = slice(*CUT["blowout"]["rows"])
    save(
        "sample",
        dict(
            rate=CUT["blowout"]["rate"],
            wind=WIND,
            told=WINDS["error"],
            effective=k.tolist(),
            own=own,
            blowout=blown
            | dict(
                reading=reading[rows].tolist(),
                source=[SOURCE[0] - rows.start, SOURCE[1]],
            ),
            levels=list(CONFIG["levels"]),
            cover=cover(plumes, rates, k, own),
            sampled=compare(found, plumes, rates, k),
            roof=roof(ground, plumes, reader, runs, k),
            published=published(ground, reader, runs["normal"], k, own, rng),
        ),
    )
