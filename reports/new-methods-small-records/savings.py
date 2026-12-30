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
    size = swings(jnp.exp(theta[0]), jax.nn.sigmoid(theta[1]), jnp.exp(theta[2]), returns)
    return jnp.mean(jnp.log(size) + 0.5 * (returns / size) ** 2)


def fitted(returns):
    """The numbers that make the returns most likely, from the best of several starts."""
    ends = []
    for usual, reaction, memory in CONFIG["starts"]:
        first = np.array([np.log(usual), np.log(reaction / (1 - reaction)), np.log(memory)])
        ends.append(minimize(lambda theta: tuple(np.asarray(x, float) for x in unlikely(theta, returns)), first, jac=True, method="BFGS"))
    best = min(ends, key=lambda end: end.fun).x
    return float(np.exp(best[0])), float(1 / (1 + np.exp(-best[1]))), float(np.exp(best[2]))


def main():
    jax.config.update("jax_enable_x64", True)
    prices = pd.read_csv(HERE / "data/markets.csv")
    fit_days, recent, block = CONFIG["fit_days"], CONFIG["recent"], CONFIG["block"]
    says, every, market, numbers = {}, [], [], {}
    for name in prices:
        returns = np.diff(np.log(prices[name].to_numpy()))
        move = 100 * np.abs(returns)
        usual, reaction, memory = fitted(returns[:fit_days])
        sizes = dict(roughness=swings(usual, reaction, memory, returns), only_yesterday=swings(usual, 1.0, CONFIG["forgets_in"], returns))
        # from the spread of a move to its mean size, on the days of the fit
        answer = {way: np.asarray(size) * move[1:fit_days].mean() / np.asarray(size)[1:fit_days].mean() for way, size in sizes.items()}
        answer["usual"] = np.full(len(move), move[:fit_days].mean())
        sums = np.cumsum(np.append(0.0, move))
        answer["month"] = np.append(np.full(recent, np.nan), (sums[recent:-1] - sums[:-recent - 1]) / recent)
        for way, value in answer.items():
            says.setdefault(way, []).append(value[fit_days:])
        every.append(move)
        market.append(np.full(len(move) - fit_days, name))
        numbers |= {f"fit.{name}.{key}": value for key, value in dict(usual=100 * usual, reaction=reaction, memory=memory).items()}
        print(f"{name}: usual {100 * usual:.2f} %, reaction {reaction:.3f}, memory {memory:.0f} days")

    days = len(every[0]) - fit_days
    split = np.tile(np.minimum(np.arange(days) // block, days // block - 1) + 1, len(every))
    truth, market = np.concatenate([move[fit_days:] for move in every]), np.concatenate(market)
    misses = {way: np.concatenate(value) - truth for way, value in says.items()}
    metrics = score(misses, dict(all=truth >= 0) | {name: market == name for name in prices}, split)
    metrics |= judge(metrics, CONFIG, days // block)
    metrics |= numbers | dict(held_out_days=float(days), usual_move=float(says["usual"][0][0]), mean_move=float(truth.mean()))
    curves = []
    for k, name in enumerate(prices):
        for first in range(0, days // block * block, block):
            asked = np.arange(first, first + block)
            lines = {way: dict(at=(asked - first + 1).tolist(), says=value[k][asked].round(3).tolist()) for way, value in says.items()}
            # the month before is shown too, since every method saw it
            shown = np.arange(fit_days + first - recent, fit_days + first + block)
            days_shown = (shown - fit_days - first + 1).tolist()
            curves.append(dict(name=f"{name}, part {first // block + 1}", at=days_shown, read=every[k][shown].round(3).tolist(), looks=[dict(seen=recent, lines=lines)]))
    write_bench(ROOT, CONFIG["bench"], metrics, curves)


if __name__ == "__main__":
    main()
