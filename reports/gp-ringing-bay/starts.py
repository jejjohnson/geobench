"""Many starts on every window: which tops they find, how much each top weighs, and what it forecasts.

    python starts.py chile        # one tsunami: five windows of twelve hours, 48 starts each

Writes `fits/<tsunami>.json` and `fits/<tsunami>.npz`.
"""

import json
import sys
import time

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
from jax.flatten_util import ravel_pytree
from model import HERE, HIDDEN, SEEN, log_joint, predict, start, windows
from pyrox.inference import EnsembleMAP

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STARTS, STEPS, RATE = CONFIG["starts"], CONFIG["steps"], CONFIG["rate"]
# two starts are on the same top if the logarithms of their sorted periods agree to this
SAME = CONFIG["same"]


def in_order(p):
    """The swings sorted by their period: the names carry no meaning."""
    k = np.argsort(p["period"])
    return {name: v[k] if v.ndim else v for name, v in p.items()}


_, back = ravel_pytree(start(jr.key(0)))
score = jax.jit(lambda v, t, y: sum(log_joint(back(v), t, y)))
slope, bend = jax.jit(jax.grad(score)), jax.jit(jax.hessian(score))


def climb(p, t, y):
    """From where Adam stopped to the very top (Newton with a safe step), and the volume under it (Laplace)."""
    v = ravel_pytree({k: jnp.asarray(a) for k, a in p.items()})[0]
    for _ in range(100):
        if abs(slope(v, t, y)).max() < 1e-6:
            break
        w, V = np.linalg.eigh(-np.asarray(bend(v, t, y)))
        step, size = (
            V @ (V.T @ np.asarray(slope(v, t, y)) / np.maximum(abs(w), 1e-2)),
            1.0,
        )
        while size > 1e-4 and not score(v + size * step, t, y) > score(v, t, y):
            size /= 2
        v = v + size * step if size > 1e-4 else v
    w, top = np.linalg.eigvalsh(-np.asarray(bend(v, t, y))), float(score(v, t, y))
    # swapping the names of the swings gives a copy of the top: six copies, or fewer if some swings are the same
    q = in_order({k: np.asarray(a) for k, a in back(v).items()})
    same = [
        max(
            abs(q["period"][j + 1] - q["period"][j]),
            abs(q["size"][j + 1] - q["size"][j]),
        )
        < 1e-4
        for j in (0, 1)
    ]
    volume = (
        np.log({0: 6, 1: 3, 2: 1}[sum(same)])
        + top
        + 0.5 * len(w) * np.log(2 * np.pi)
        - 0.5 * np.log(np.maximum(w, 1e-2)).sum()
    )
    return (
        q,
        top,
        float(volume),
        float(w.min()),
    )


def nats(truth, m, v):
    return float((-0.5 * ((truth - m) ** 2 / v + np.log(2 * np.pi * v))).mean())


if __name__ == "__main__":
    tsunami = sys.argv[1]
    t, new = 0.1 * jnp.arange(SEEN), 0.1 * jnp.arange(SEEN, SEEN + HIDDEN)
    many = EnsembleMAP(
        log_joint,
        start,
        optax.adam(optax.cosine_decay_schedule(RATE, STEPS)),
        ensemble_size=STARTS,
    )
    ahead = jax.jit(jax.vmap(predict, (0, None, None, None)))
    said, kept = [], {}
    for i, (name, since, y, truth) in enumerate(windows()):
        if name != tsunami:
            continue
        begin, y = time.perf_counter(), jnp.asarray(y)
        out = many.run(jr.key(i), STEPS, t, y)
        m, v = (np.asarray(a) for a in ahead(out.params, t, y, new))
        seconds = time.perf_counter() - begin
        ends = [
            in_order({k: np.asarray(a[j]) for k, a in out.params.items()})
            for j in range(STARTS)
        ]
        lasts, tops, which = -np.asarray(out.losses[:, -1]), [], np.full(STARTS, -1)
        for j in np.argsort(-lasts):
            near = [
                k
                for k, q in enumerate(tops)
                if abs(ends[j]["period"] - q["end"]).max() < SAME
            ]
            if not near:
                p, top, volume, sharp = climb(ends[j], t, y)
                near = [k for k, q in enumerate(tops) if abs(top - q["top"]) < 1e-3]
            if not near:
                tops.append(
                    dict(
                        end=ends[j]["period"],
                        p=p,
                        top=top,
                        volume=volume,
                        bend=sharp,
                        starts=0,
                    )
                )
                near = [len(tops) - 1]
            which[j] = near[0]
            tops[near[0]]["starts"] += 1
        tops_m, tops_v = zip(*(predict(q["p"], t, y, new) for q in tops), strict=True)
        tops_m, tops_v = np.asarray(tops_m), np.asarray(tops_v)
        # a start that is still on a saddle has no volume, and no weight
        volume = np.array([q["volume"] if q["bend"] > 0 else -np.inf for q in tops])
        weight = np.exp(volume - volume.max())
        weight /= weight.sum()
        best = int(np.argmax([q["top"] for q in tops]))
        w_m = weight @ tops_m
        forecasts = dict(
            best=(tops_m[best], tops_v[best]),
            equal=(m.mean(0), (v + m**2).mean(0) - m.mean(0) ** 2),
            weighted=(w_m, weight @ (tops_v + tops_m**2) - w_m**2),
        )
        judged = {k: nats(truth, *f) for k, f in forecasts.items()}
        judged["one"] = [nats(truth, m[j], v[j]) for j in range(STARTS)]
        said.append(
            dict(
                since=since,
                seconds=seconds,
                nats=judged,
                error={k: rms(truth - f[0]) for k, f in forecasts.items()}
                | {"nothing": rms(truth)},
                inside={
                    k: float((abs(truth - f[0]) < 1.96 * np.sqrt(f[1])).mean())
                    for k, f in forecasts.items()
                },
                tops=[
                    dict(
                        starts=q["starts"],
                        top=q["top"],
                        volume=q["volume"],
                        bend=q["bend"],
                        weight=float(w),
                    )
                    | {k: np.exp(a).tolist() for k, a in q["p"].items()}
                    for q, w in zip(tops, weight, strict=True)
                ],
            )
        )
        kept[f"{i}_climb"], kept[f"{i}_which"] = (
            -np.asarray(out.losses[:, ::5]).astype("float32"),
            which,
        )
        for k, f in forecasts.items():
            kept[f"{i}_{k}"] = np.stack([f[0], np.sqrt(f[1])]).astype("float32")
        kept[f"{i}_tops"] = np.stack([tops_m, np.sqrt(tops_v)], 1).astype("float32")
        print(
            name,
            since,
            f"{seconds:.0f} s, {len(tops)} tops;",
            {k: round(a, 2) for k, a in judged.items() if k != "one"},
            "one:",
            round(float(np.mean(judged["one"])), 2),
            flush=True,
        )
        for q in sorted(said[-1]["tops"], key=lambda q: -q["top"])[:4]:
            print(
                "   ",
                q["starts"],
                round(q["top"], 1),
                f"{q['weight']:.2f}",
                np.round(q["period"], 1),
                np.round(q["size"], 1),
                round(q["memory"], 1),
                round(q["noise"], 1),
                f"{q['bend']:.1g}",
            )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{tsunami}.json").write_text(json.dumps(said, indent=1))
    np.savez_compressed(HERE / f"fits/{tsunami}.npz", **kept)
