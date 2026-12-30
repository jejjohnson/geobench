"""How far four stock markets move on the next day, by the Roughness of systemax.

    pixi run dvc repro reports/new-methods-small-records/dvc.yaml:savings

Research on a method, and no advice: it says how large a move may be, never which way.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from systemax.systems import Roughness, RoughnessParams

from geobench.tutorials.benches import judge, score, write_bench
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = read_settings(__file__)


def swings(usual, reaction, memory, returns):
    """What systemax expects on the eve of every day, σ."""
    model = Roughness(RoughnessParams(usual=usual, reaction=reaction, memory=memory))
    return model.swing(model.season(model.start(), returns))


@jax.jit
@jax.value_and_grad
def unlikely(theta, returns):
    """−log p(returns) of a normal law with the size of each eve, but for a constant, and its slope."""
    size = swings(
        jnp.exp(theta[0]), jax.nn.sigmoid(theta[1]), jnp.exp(theta[2]), returns
    )
    return jnp.mean(jnp.log(size) + 0.5 * (returns / size) ** 2)


def fitted(returns, starts):
    """The numbers that make the returns most likely, from the best of several starts."""
    ends = []
    for usual, reaction, memory in starts:
        first = np.array(
            [np.log(usual), np.log(reaction / (1 - reaction)), np.log(memory)]
        )
        ends.append(
            minimize(
                lambda theta: tuple(
                    np.asarray(x, float) for x in unlikely(theta, returns)
                ),
                first,
                jac=True,
                method="BFGS",
            )
        )
    best = min(ends, key=lambda end: end.fun).x
    return (
        float(np.exp(best[0])),
        float(1 / (1 + np.exp(-best[1]))),
        float(np.exp(best[2])),
    )


def answers(move, returns, fit_days, starts):
    """What each method says of the size of each day's move [%], and the fitted numbers."""
    recent = CONFIG["recent"]
    usual, reaction, memory = fitted(returns[:fit_days], starts)
    sizes = dict(
        roughness=swings(usual, reaction, memory, returns),
        only_yesterday=swings(usual, 1.0, CONFIG["forgets_in"], returns),
    )
    # from the spread of a move to its mean size, on the days of the fit
    says = {
        way: np.asarray(size)
        * move[1:fit_days].mean()
        / np.asarray(size)[1:fit_days].mean()
        for way, size in sizes.items()
    }
    says["usual"] = np.full(len(move), move[:fit_days].mean())
    sums = np.cumsum(np.append(0.0, move))
    says["month"] = np.append(
        np.full(recent, np.nan), (sums[recent:-1] - sums[: -recent - 1]) / recent
    )
    return says, dict(usual=100 * usual, reaction=reaction, memory=memory)


def scored(prices, fit_days, starts, verdicts):
    """The scores of the days after the fit, and what the plots draw: name → (move, says)."""
    drawn, numbers, block = {}, {}, CONFIG["block"]
    for name in prices:
        returns = np.diff(np.log(prices[name].to_numpy()))
        move = 100 * np.abs(returns)
        says, found = answers(move, returns, fit_days, starts)
        drawn[name] = move, says
        numbers |= {f"fit.{name}.{key}": value for key, value in found.items()}
    days = len(move) - fit_days
    split = np.tile(
        np.minimum(np.arange(days) // block, days // block - 1) + 1, len(drawn)
    )
    truth = np.concatenate([move[fit_days:] for move, _ in drawn.values()])
    market = np.repeat(list(drawn), days)
    misses = {
        way: np.concatenate([own[way][fit_days:] for _, own in drawn.values()]) - truth
        for way in says
    }
    metrics = score(
        misses, dict(all=truth >= 0) | {name: market == name for name in drawn}, split
    )
    print(f"fitted to {fit_days} days from {len(starts)} starts:")
    metrics |= judge(metrics, CONFIG | dict(verdicts=verdicts), days // block)
    return metrics | numbers | dict(
        held_out_days=float(days), mean_move=float(truth.mean())
    ), drawn


def main():
    jax.config.update("jax_enable_x64", True)
    prices = pd.read_csv(HERE / "data/markets.csv")
    fit_days, recent, block = CONFIG["fit_days"], CONFIG["recent"], CONFIG["block"]
    metrics, drawn = scored(prices, fit_days, CONFIG["starts"], CONFIG["verdicts"])
    # the first comparison again, to see if it hangs on where the fit ends or starts
    others = {
        f"fit_{days}_days": (days, CONFIG["starts"]) for days in CONFIG["also_fit_days"]
    }
    others["one_start"] = fit_days, CONFIG["starts"][:1]
    for other, how in others.items():
        again, _ = scored(prices, *how, CONFIG["verdicts"][:1])
        metrics |= {
            f"{other}.{key}": again[f"verdict.main.{key}"]
            for key in ("skill", "gain", "gain_spread", "passed")
        }

    curves = []
    for name, (move, says) in drawn.items():
        for first in range(
            fit_days, fit_days + int(metrics["held_out_days"]) // block * block, block
        ):
            asked = np.arange(first, first + block)
            lines = {
                way: dict(
                    at=(asked - first + 1).tolist(), says=value[asked].round(3).tolist()
                )
                for way, value in says.items()
            }
            # the month before is shown too, since every method saw it
            shown = np.arange(first - recent, first + block)
            curves.append(
                dict(
                    name=f"{name}, part {(first - fit_days) // block + 1}",
                    at=(shown - first + 1).tolist(),
                    read=move[shown].round(3).tolist(),
                    looks=[dict(seen=recent, lines=lines)],
                )
            )
    write_bench(ROOT, CONFIG["bench"], metrics, curves)


if __name__ == "__main__":
    main()
