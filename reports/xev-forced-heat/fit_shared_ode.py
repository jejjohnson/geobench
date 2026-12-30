"""Tutorial 11.3: one hidden curve for 41 stations. What each station says alone, what they say together, with and without a push that hits all of them in a hot year, a box or a network as the curve, the years after 2000, and made-up records with a known curve. Writes `fits/shared_ode.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from box import DELAYS, driven, forcing, respond, shapes, to_come
from laws import three
from maps import YEARS
from pyrox_xtreme.primitives import gev_log_prob, gev_survival
from scipy.stats import genextreme, norm
from stations import FORCE, apart, far_enough, fit, records
from weigh import HERE, foreseen, posterior

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KEY = jax.random.key(CONFIG["seed"])
SPLIT = CONFIG["split"]


def laws_of(s):
    """Location, scale and shape of each draw, without the push of a hot year: (draw, year, station) and (draw, 1, station)."""
    where = s["level"][:, None] + s["loading"][:, None] * s["curve"][..., None]
    return where, np.exp(s["log_scale"])[:, None], s["shape"][:, None, None]


@jax.jit
def _later(tops, seen, where, scale, shape, size):
    """log p of the years, all stations at once, and of each station on its own: over the draws and the push. The push is on a grid."""
    grid = jnp.linspace(-CONFIG["reach"], CONFIG["reach"], CONFIG["grid"])
    log_p = -0.5 * grid**2
    log_p -= jax.nn.logsumexp(log_p)

    def one(draw):
        w, s, xi, k = draw
        each = gev_log_prob(tops, w + k * grid[:, None, None], s, xi)
        each = jnp.where(seen, each, 0.0)  # (push, year, station)
        return (
            jax.nn.logsumexp(each.sum(-1) + log_p[:, None], 0),
            jax.nn.logsumexp(each + log_p[:, None, None], 0),
        )

    joint, single = jax.lax.map(one, (where, scale, shape, size))
    mean = lambda v: jax.nn.logsumexp(v, 0) - jnp.log(len(v))
    return mean(joint), mean(single)


def score(s, tops, seen):
    """The log-scores of the years after the split, nats."""
    late = split_after()
    where, scale, shape = laws_of(s)
    size = s.get("size", np.zeros(len(where)))
    y = np.where(seen, tops, 40.0)[late]
    joint, single = _later(y, seen[late], where[:, late], scale, shape, size)
    return dict(joint=float(joint.sum()), single=float(single.sum() / seen[late].sum()))


def split_after():
    return np.asarray(YEARS) > SPLIT


def together_or_not(kind, together, early, close=True):
    """One fit of all stations, and what the page says about it. Without `close`, of two close stations only one counts."""
    tops, about = records()
    if not close:
        some = far_enough(tops, about)
        tops, about = tops[:, some], about.iloc[some]
    seen = np.isfinite(tops)
    if early:
        s, how = fit(KEY, tops, seen & ~split_after()[:, None], kind, together)
        return dict(kind=kind, together=together, how=how, later=score(s, tops, seen))
    s, how = fit(KEY, tops, seen, kind, together)
    z = s["curve"] - s["curve"][:, :1]
    rise = z[:, -1:]
    out = dict(
        kind=kind,
        together=together,
        how=how,
        curve=np.round(three(s["curve"]), 3).tolist(),
        rise=three(rise[:, 0]),
        moved=np.round(three(rise * s["loading"]), 3).tolist(),
        loading=np.round(three(s["loading"]), 3).tolist(),
        apart=three(s["apart"]),
        shape=three(s["shape"]),
        scale=np.round(three(np.exp(s["log_scale"])), 3).tolist(),
        level=np.round(three(s["level"]), 3).tolist(),
    )
    low = about.altitude.to_numpy() < CONFIG["low"]
    gap = (rise * s["loading"])[:, ~low].mean(1) - (rise * s["loading"])[:, low].mean(1)
    out["inland"] = dict(count=int((~low).sum()), gap=three(gap))
    if "log_delay" in s:
        out["delay"] = three(np.exp(s["log_delay"]))
        edges = np.linspace(0, np.log(DELAYS[-1]), CONFIG["bars"] + 1)
        out["bars"] = (np.histogram(s["log_delay"], edges)[0] / len(rise)).tolist()
        out["still"] = still_to_come(s)
    if together:
        out |= dict(size=three(s["size"]), push=np.round(three(s["push"]), 3).tolist())
    out["left"] = left_over(s, tops, seen)
    return out


def still_to_come(s):
    """How much the hidden curve still moves until the last year if the forcing stays, °C."""
    long = jnp.asarray(to_come(forcing(), "stays"))
    ahead = len(long) - len(FORCE)
    r = np.asarray(
        jax.vmap(lambda d: respond(long, jnp.exp(d)))(jnp.asarray(s["log_delay"]))
    )
    now, then, begin = r[:, -1 - ahead], r[:, -1], r[:, -len(YEARS) - ahead]
    return three(s["rise"] * (then - now) / (now - begin))


def left_over(s, tops, seen):
    """The correlation of each two stations in what the law leaves unexplained, against their distance."""
    where, scale, shape = laws_of(s)
    if "push" in s:
        where = where + s["push"][..., None]
    some = slice(None, None, len(where) // CONFIG["some"])
    above = gev_survival(
        np.where(seen, tops, 40.0), where[some], scale[some], shape[some]
    )
    z = np.asarray(norm.isf(np.clip(above, 1e-9, 1 - 1e-9))).mean(0)
    pairs = []
    for i in range(z.shape[1]):
        for j in range(i):
            both = seen[:, i] & seen[:, j]
            pairs.append(np.corrcoef(z[both, i], z[both, j])[0, 1])
    return np.round(pairs, 3).tolist()


def by_itself():
    """Every station with its own box, as in 11.2."""
    tops, _ = records()
    table, many = forcing(), 2 ** CONFIG["log_curves"]
    force = table.total.to_numpy()
    shape = shapes(force, int(table.index[0]))[0]
    curves, warm, which = driven(
        KEY, many, shape, np.full(len(DELAYS), 1 / len(DELAYS))
    )
    warm, which = np.asarray(warm), np.asarray(which)
    out = dict(moved=[], delay=[], worth=[], single=0.0)
    for y in tops.T:
        seen = np.isfinite(y)
        y = np.where(seen, y, np.nanmedian(y))
        said = posterior(KEY, y, curves, seen)
        out["moved"].append(three(warm[said.curve]))
        out["delay"].append(three(DELAYS[which[said.curve]]))
        out["worth"].append(said.worth)
        said = posterior(KEY, y, curves, seen & ~split_after())
        out["single"] += float(foreseen(said, curves, y)[seen & split_after()].sum())
    out["single"] /= np.isfinite(tops)[split_after()].sum()
    return out


def made(number, together, truth):
    """One made-up set of records with the gaps of the real one: what a fit says about the delay and the rise."""
    tops, _ = records()
    seen, asked = np.isfinite(tops), CONFIG["made"]
    rng = np.random.default_rng([CONFIG["seed"], number])
    r = np.asarray(respond(FORCE, asked["delay"]))[-len(YEARS) :]
    z = asked["rise"] * (r - r.mean()) / (r[-1] - r[0])
    loading = rng.normal(1, asked["apart"], tops.shape[1])
    push = rng.normal(0, asked["size"], len(YEARS))
    where = np.array(truth["level"]) + loading * z[:, None] + push[:, None]
    y = genextreme.rvs(
        -truth["shape"], loc=where, scale=np.array(truth["scale"]), random_state=rng
    )
    s, how = fit(
        jax.random.fold_in(KEY, number), y, seen, "box", together, **asked["nuts"]
    )
    rise = s["curve"][:, -1] - s["curve"][:, 0]
    return dict(
        number=number,
        together=together,
        delay=three(np.exp(s["log_delay"])),
        rise=three(rise),
        diverging=how["diverging"],
    )


if __name__ == "__main__":
    tops, about = records()
    out = dict(
        years=[int(YEARS[0]), int(YEARS[-1]), int(YEARS[-1])],
        stations=about.drop(columns=["station_id", "cell"]).to_dict("list"),
        maxima=[[None if np.isnan(v) else v for v in y] for y in tops.T],
        apart=[
            round(float(apart(about)[i, j]))
            for i in range(len(about))
            for j in range(i)
        ],
        own=by_itself(),
    )
    print(
        "own",
        np.median(out["own"]["delay"], 0),
        min(out["own"]["worth"]),
        out["own"]["single"],
        flush=True,
    )
    jobs = [
        (k, t, False)
        for k, t in (("box", True), ("box", False), ("network", True), ("line", True))
    ]
    jobs += [
        (k, t, True)
        for k, t in (("box", True), ("box", False), ("network", True), ("line", True))
    ]
    jobs += [("box", True, False, False)]
    found = run_jobs(together_or_not, jobs, cores=CONFIG["cores"])
    out["fits"] = found[:4]
    out["later"] = found[4:8]
    out["thin"] = found[8]
    out["thin"]["stations"] = len(out["thin"]["moved"])
    real = found[0]
    truth = dict(
        level=[v[0] for v in real["level"]],
        scale=[v[0] for v in real["scale"]],
        shape=real["shape"][0],
    )
    out["truth"] = truth
    jobs = [
        (i, t, truth) for i in range(CONFIG["made"]["records"]) for t in (True, False)
    ]
    out["made"] = run_jobs(made, jobs, cores=CONFIG["cores"])
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/shared_ode.json").write_text(json.dumps(out))
    for f in [*out["fits"], out["thin"]]:
        print(
            f["kind"],
            f["together"],
            f["how"],
            {
                k: np.round(f[k], 2).tolist()
                for k in ("rise", "delay", "apart", "shape", "size", "still")
                if k in f
            },
            f["inland"],
        )
    for f in out["later"]:
        print(f["kind"], f["together"], f["how"], f["later"])
    for t in (True, False):
        rows = [m for m in out["made"] if m["together"] is t]
        for k, v in (
            ("delay", CONFIG["made"]["delay"]),
            ("rise", CONFIG["made"]["rise"]),
        ):
            q = np.array([m[k] for m in rows])
            print(
                "made",
                t,
                k,
                np.median(q, 0).round(2),
                "holds",
                ((q[:, 1] < v) & (v < q[:, 2])).mean(),
            )
