"""Tutorial 14.4: fields learned by a network with a narrow door, and by a flow that gives every pixel a likelihood."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from door import redraw, train
from gauss_flows_models.flows import coupling_gaussianization_flow
from gauss_flows_models.inference import fit_gaussianization_flow
from ground import linear, load, patterns, read_gas, spread
from light import save
from paramax import unwrap
from scipy.stats import multivariate_normal

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def doors(g, learn, test):
    """Doors and patterns of several widths: what they miss, and how much of a plume they let through."""
    used = g.feels | g.free
    feels = g.feels[used]
    y, noise = g.ln[..., used], g.noise[..., used]
    shadow = np.zeros(used.sum())
    shadow[feels] = g.shadow(CONFIG["plume"])
    rows = []
    for code in CONFIG["codes"]:
        door, _ = train(y[learn], noise[learn], code, CONFIG["steps"], CONFIG["seed"])
        mean, p, _ = patterns(y[learn], code)
        ways = {"door": lambda v, d=door: redraw(d, v), "patterns": lambda v, m=mean, q=p: m + (v - m) @ q @ q.T}
        row = dict(code=code)
        for name, way in ways.items():
            see = lambda v: (v - way(v))[:, feels]
            e = see(y[learn])
            cov, level = np.cov(e.T), e.mean(0)
            gas, _ = read_gas(g, see(y[test]) - level, cov)
            more, _ = read_gas(g, see(y[test] + shadow) - level, cov)
            kept = float(np.median(more - gas) / CONFIG["plume"])
            row[name] = dict(miss=float((see(y[test]) - level).std()), false=float(gas.std()), middle=spread(gas), kept=kept, honest=float(gas.std()) / kept)
        rows.append(row)
        print({k: v if k == "code" else {a: round(b, 3) for a, b in v.items()} for k, v in row.items()}, flush=True)
    return rows


def scores(g, learn):
    """The filter's score of every pixel in standard deviations, and the numbers that say what ground it is on."""
    guess = g.even(g.hide(linear(CONFIG["patterns"]), seen=learn), seen=learn)
    e = g.y - guess
    cov = np.cov(e[learn].T)
    w = np.linalg.solve(cov, g.target)
    sd = np.sqrt(g.target @ w)  # of the sum below
    score = (e - e[learn].mean(0)) @ w / sd
    mean, p, size = patterns(g.x[learn], CONFIG["context"])
    where = (g.x - mean) @ p / np.sqrt(size)
    return score, where, sd


if __name__ == "__main__":
    g = load(CONFIG["scene"])
    test = g.good & np.isin(g.fold, CONFIG["test"])
    learn = g.good & ~test
    score, where, per = scores(g, learn)
    c = CONFIG["flow"]
    data = np.concatenate([score[..., None], where], -1)

    def taught(v, seed):
        """ln density of a flow that learned from the rows of `v`."""
        flow = coupling_gaussianization_flow(jax.random.key(seed), n_dims=v.shape[-1], n_layers=c["layers"], n_bins=c["bins"], nn_width=c["width"], interval=c["interval"])
        flow, _ = fit_gaussianization_flow(jax.random.key(seed + 1), flow, v, learning_rate=c["rate"], max_epochs=c["epochs"], max_patience=c["patience"], batch_size=c["batch"], show_progress=False)
        density = eqx.filter_jit(lambda v: unwrap(flow).log_prob(v))
        return lambda v: np.concatenate([np.asarray(density(jnp.asarray(v[i : i + 8192]))) for i in range(0, len(v), 8192)])

    ln = taught(data[learn], CONFIG["seed"])
    gauss = multivariate_normal(data[learn].mean(0), np.cov(data[learn].T)).logpdf
    held = data[test]
    bits = dict(flow=float(ln(held).mean()), gauss=float(gauss(held).mean()))
    print("ln likelihood of hidden pixels", bits, flush=True)

    # a plume moves a pixel along the first axis only. How much likelier is the pixel once a plume is taken out?
    strengths = np.arange(CONFIG["look"]["step"], CONFIG["look"]["most"], CONFIG["look"]["step"])

    def flows_say(v):
        """The largest gain in ln likelihood over all strengths."""
        base = ln(v)
        best = np.full(len(v), -np.inf)
        for a in strengths:
            moved = v.copy()
            moved[:, 0] -= a
            best = np.maximum(best, ln(moved) - base)
        return best

    clean = dict(filter=held[:, 0], flow=flows_say(held))
    tail = [[k, float((held[:, 0] > k).mean()), float((held[:, 0] < -k).mean())] for k in range(1, 7)]
    print("beyond k sd", tail)
    found = {}
    for alarm in CONFIG["alarms"]:
        cut = {n: np.quantile(v, 1 - alarm) for n, v in clean.items()}
        rows = []
        for gas in CONFIG["implants"]:
            hit = held.copy()
            hit[:, 0] += gas * per
            now = dict(filter=hit[:, 0], flow=flows_say(hit))
            rows.append([gas, *(float((now[n] > cut[n]).mean()) for n in ("filter", "flow"))])
        found[str(alarm)] = rows
        print(alarm, np.round(rows, 3).tolist(), flush=True)

    # strange ground: a flow that knows the ground only, and never the score
    ground = taught(data[learn][:, 1:], CONFIG["seed"])
    every = np.full(g.good.shape, np.nan)
    every[g.good] = ground(data[g.good][:, 1:])
    rare = every[test] < np.quantile(every[test], 0.01)
    size = np.abs(score[test])
    loud = size > np.quantile(size, 0.99)
    both = dict(loud_in_rare=float(loud[rare].mean()), by_chance=0.01, size_in_rare=float(score[test][rare].std()), size_elsewhere=float(score[test][~rare].std()))
    print(both)
    save("learn", dict(doors=doors(g, learn, test), likelihood=bits, found=found, tail=tail, rare=both, per=float(1 / per), pixels=[int(learn.sum()), int(test.sum())]))
    np.savez_compressed("fits/learn.npz", good=g.good, rgb=g.rgb, score=score, like=every)
