"""Tutorial 27.6: the emission between two passes. An Ornstein-Uhlenbeck process on the
logarithm of a landfill's emission, with a Kalman filter that forgets."""

import numpy as np
from landfills import all_looks
from scipy.stats import norm
from site_record import TAILS, ends, law_of, save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
logs = lambda a, b, n: np.geomspace(a, b, int(n))
LASTS, SPREADS, FAULTS = (logs(*CONFIG[k]) for k in ("lasts", "spreads", "faults"))
LOOSE = CONFIG["loose"]
Z = norm.ppf(TAILS[1])


def looks_at(table, site):
    """Days since the first look, the logarithm of each rate and its reported error."""
    its = table[(table.site == site) & table.seen]
    days = its.days.to_numpy()
    return (
        days - days[0],
        np.log(its.rate.to_numpy()),
        np.sqrt(np.log1p((its.error / its.rate).to_numpy() ** 2)),
    )


def filtered(days, y, error, last, spread, fault, out=()):
    """The filter for many values of the three numbers at once. The state holds the mean
    and the distance from it. Gives the log chance of each look given those before it,
    what the filter expected, and how sure it was. Looks in `out` are not learned from."""
    shape = np.broadcast(last, spread, fault).shape
    mean, off = np.zeros((2, *shape))
    vm, vo, cov = (
        np.full(shape, LOOSE),
        np.broadcast_to(spread**2, shape),
        np.zeros(shape),
    )
    chance, expect, sure = [], [], []
    before = days[0]
    for i, (t, v, e) in enumerate(zip(days, y, error, strict=True)):
        # between two passes the distance shrinks, and its variance goes back to usual
        keep = np.exp(-(t - before) / last)
        off, cov, vo, before = (
            keep * off,
            keep * cov,
            keep**2 * vo + (1 - keep**2) * spread**2,
            t,
        )
        total = vm + vo + 2 * cov + (fault * e) ** 2
        miss = v - mean - off
        chance.append(-0.5 * (np.log(2 * np.pi * total) + miss**2 / total))
        expect.append(mean + off)
        sure.append(np.sqrt(total))
        if i in out:
            continue
        gm, go = (vm + cov) / total, (vo + cov) / total
        mean, off = mean + gm * miss, off + go * miss
        vm, vo, cov = vm - gm**2 * total, vo - go**2 * total, cov - gm * go * total
    return np.array(chance), np.array(expect), np.array(sure)


def grid(faults=FAULTS):
    return tuple(g.ravel() for g in np.meshgrid(LASTS, SPREADS, faults, indexing="ij"))


def posterior(total, tries):
    law = law_of(total)
    i = total.argmax()
    names = ("last", "spread", "fault")
    return dict(
        best={k: v[i] for k, v in zip(names, tries, strict=True)},
        ends={k: ends(v, law) for k, v in zip(names, tries, strict=True)},
        by_last=law.reshape(len(LASTS), -1).sum(1),
    ), law


def paths(days, y, error, at, last, spread, fault, draws, rng):
    """Curves of the emission's logarithm at the times `at`, given the looks."""
    kernel = lambda a, b: spread**2 * np.exp(-np.abs(a[:, None] - b) / last)
    inside = kernel(days, days) + np.diag((fault * error) ** 2)
    across, one = kernel(at, days), np.ones(len(days))
    solve = lambda b: np.linalg.solve(inside, b)
    sharp = one @ solve(one)
    mean = one @ solve(y) / sharp
    rest = 1 - across @ solve(one)
    middle = mean + across @ solve(y - mean)
    spreads = kernel(at, at) - across @ solve(across.T) + np.outer(rest, rest) / sharp
    root = np.linalg.cholesky(spreads + 1e-9 * np.eye(len(at)))
    return middle + rng.normal(size=(draws, len(at))) @ root.T


def rivals(days, y, error, tries):
    """Each look told from those before it: by the filter, whose three numbers also come
    from the looks before, by the last look, and by the mean of all so far."""
    chance, expect, sure = filtered(days, y, error, *tries)
    so_far = np.cumsum(chance, 0)
    rows = []
    for i in range(CONFIG["others"]["plumes"], len(y)):
        law = law_of(so_far[i - 1])
        mean = law @ expect[i]
        var = law @ (sure[i] ** 2 + (expect[i] - mean) ** 2)
        gaps = np.diff(y[:i])
        rows.append(
            dict(
                gap=days[i] - days[i - 1],
                filter=[mean, np.sqrt(var)],
                last=[y[i - 1], np.sqrt((gaps**2).mean())],
                mean=[y[:i].mean(), y[:i].std(ddof=1) * np.sqrt(1 + 1 / i)],
                truth=y[i],
            )
        )
    score = {}
    for k in ("filter", "last", "mean"):
        m, s = np.array([r[k] for r in rows]).T
        truth = np.array([r["truth"] for r in rows])
        z = (truth - m) / s
        score[k] = dict(
            error=np.sqrt(((truth - m) ** 2).mean()),
            log=norm.logpdf(z).sum() - np.log(s).sum(),
            held=(np.abs(z) < Z).mean(),
            looks=len(rows),
        )
    return dict(rows=rows, score=score)


def few_passes(best, error, rng):
    """Made years with our landfill's curve, and the range of the year's mean from some
    passes, close together or spread out: from the scatter of the looks, as if each was
    news, and from the curve that forgets."""
    c, out = CONFIG["few"], []
    at = np.arange(0, c["span"], CONFIG["step"]) + CONFIG["step"] / 2
    last, spread, fault = best["last"], best["spread"], best["fault"]
    keep = np.exp(-CONFIG["step"] / last)
    for n in c["passes"]:
        for plan in ("spread", "bunch"):
            held = dict(scatter=[], curve=[])
            wide = dict(scatter=[], curve=[])
            for _ in range(c["years"]):
                x = np.empty(len(at))
                x[0] = rng.normal()
                for t, e in enumerate(rng.normal(size=len(at) - 1), 1):
                    x[t] = keep * x[t - 1] + np.sqrt(1 - keep**2) * e
                q = np.exp(spread * x)
                truth = q.mean()
                span = (
                    len(at) if plan == "spread" else round(c["bunch"] / CONFIG["step"])
                )
                start = rng.integers(len(at) - span + 1)
                i = np.sort(start + rng.choice(span, n, replace=False))
                e = rng.choice(error, n)
                y = np.log(q[i]) + fault * e * rng.normal(size=n)
                # the mean of the looks, freed from what their errors add to it
                rate = np.exp(y - (fault * e) ** 2 / 2)
                m, s = rate.mean(), rate.std(ddof=1) / np.sqrt(n)
                ranges = dict(
                    scatter=(m - Z * s, m + Z * s),
                    curve=np.quantile(
                        np.exp(
                            paths(
                                at[i],
                                y,
                                e,
                                at[:: CONFIG["shown"]],
                                last,
                                spread,
                                fault,
                                c["draws"],
                                rng,
                            )
                        ).mean(1),
                        TAILS,
                    ),
                )
                for k, (a, b) in ranges.items():
                    held[k].append(a <= truth <= b)
                    wide[k].append((b - a) / truth)
            out.append(
                dict(
                    passes=n,
                    plan=plan,
                    held={k: np.mean(v) for k, v in held.items()},
                    wide={k: np.median(v) for k, v in wide.items()},
                )
            )
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    table = all_looks()
    days, y, error = looks_at(table, CONFIG["site"])
    tries = grid()
    total = filtered(days, y, error, *tries)[0].sum(0)
    fit, _ = posterior(total, tries)
    still = (
        filtered(
            days, y, error, LASTS[:1], np.array([CONFIG["still"]]), FAULTS[:, None]
        )[0]
        .sum(0)
        .max()
    )
    # every landfill with enough plumes that is nearly always seen, with one common answer
    by = table.groupby("site").seen.agg(["sum", "mean"])
    limits = CONFIG["others"]
    sites = by.index[(by["sum"] >= limits["plumes"]) & (by["mean"] >= limits["seen"])]
    each = {
        int(s): filtered(*looks_at(table, s), *tries)[0].sum(0)
        for s in sites
        if s != CONFIG["site"]
    }
    common, _ = posterior(sum(each.values()), tries)
    b = fit["best"]
    at = np.arange(0, days[-1] + CONFIG["step"], CONFIG["step"])
    curves = np.exp(paths(days, y, error, at, **b, draws=CONFIG["draws"], rng=rng))
    ahead = np.array(CONFIG["ahead"], float)
    usual = np.median(error) * b["fault"]
    trust = b["spread"] ** 2 / (b["spread"] ** 2 + usual**2)
    keep = np.exp(-ahead / b["last"])
    save(
        "between",
        dict(
            looks=dict(
                days=days,
                rate=np.exp(y),
                error=error,
                first=str(table[table.site == CONFIG["site"]].when.min().date()),
            ),
            grid=LASTS,
            fit=dict(fit, gain=total.max() - still),
            common=dict(common, sites=len(each), looks=int(sum(by["sum"][list(each)]))),
            curve=dict(
                days=at,
                **dict(
                    zip(
                        ("low", "middle", "high"),
                        np.quantile(curves, [TAILS[0], 0.5, TAILS[1]], axis=0),
                        strict=True,
                    )
                ),
                some=curves[:3],
            ),
            year=dict(
                curve=np.quantile(curves.mean(1), [TAILS[0], 0.5, TAILS[1]]),
                looks=np.exp(y).mean(),
                scatter=np.exp(y).std(ddof=1) / np.sqrt(len(y)) * Z,
            ),
            ahead=dict(
                days=ahead,
                error=usual,
                usual=b["spread"],
                left=b["spread"] * np.sqrt(1 - trust * keep**2),
            ),
            rivals=rivals(days, y, error, tries),
            few=few_passes(b, error, rng),
        ),
    )
