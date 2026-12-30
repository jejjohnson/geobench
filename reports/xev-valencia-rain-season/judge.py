"""Which rate gives the right chance for a window? Records are drawn from the smooth rate of the fit, and fitted with each of the three. Writes `fits/judged.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from season import CONFIG as KEPT
from season import (
    ENDS,
    HERE,
    ahead_of,
    by_month,
    month_law,
    fit_waves,
    in_window,
    phase_of,
    share_of_months,
    waves,
)

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
MANY = KEPT["waves"]


@jax.jit
def smooth(phase, mask, years, noise, rows):
    """Draws of the expected number of storms in each window, from a normal law around the most likely coefficients."""
    beta, cov = fit_waves(phase, mask, years, MANY)
    draws = beta + noise @ jnp.linalg.cholesky(cov).T
    return [jnp.exp(draws @ w.T).sum(1) / 365 for w in rows]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/fit.json").read_text())
    beta, rng = np.array(fit["beta"]), np.random.default_rng(CONFIG["seed"])
    ahead = ahead_of(beta)
    ends = np.linspace(0, 1, len(ahead))
    windows = {k: (phase_of(d), n) for k, (d, n) in CONFIG["windows"].items()}
    rows = [waves(in_window(*w), MANY) for w in windows.values()]
    truth = {
        k: float(-np.expm1(-np.exp(np.asarray(r) @ beta).sum() / 365))
        for k, r in zip(windows, rows, strict=True)
    }
    noise = jnp.asarray(rng.standard_normal((CONFIG["cells"], len(beta))))
    prior, out = KEPT["prior"]["months"], dict(truth=truth)
    for years in CONFIG["years"]:
        found = {k: {m: [] for m in ("constant", "months", "waves")} for k in windows}
        size = int(3 * years * ahead[-1])
        for _ in range(CONFIG["records"]):
            n = rng.poisson(years * ahead[-1])
            phase = np.interp(rng.uniform(0, ahead[-1], n), ahead, ends)
            total = smooth(
                np.pad(phase, (0, size - n)),
                np.arange(size) < n,
                float(years),
                noise,
                rows,
            )
            law = month_law(by_month(phase), years)
            monthly = law.rvs((CONFIG["cells"], 12), random_state=rng)
            flat = rng.gamma(
                n + prior["shape"], 1 / (years + prior["years"]), CONFIG["cells"]
            )
            for (k, w), t in zip(windows.items(), total, strict=True):
                found[k]["constant"].append(np.quantile(flat * w[1] / 365, ENDS))
                found[k]["months"].append(
                    np.quantile(monthly @ share_of_months(*w), ENDS)
                )
                found[k]["waves"].append(np.quantile(t, ENDS))
        out[str(years)] = {}
        for k, laws in found.items():
            out[str(years)][k] = {}
            for law, q in laws.items():
                middle, low, high = -np.expm1(-np.array(q)).T
                out[str(years)][k][law] = dict(
                    inside=float(((low <= truth[k]) & (truth[k] <= high)).mean()),
                    error=float(rms(middle - truth[k])),
                    width=float(np.median(high - low)),
                )
    (HERE / "fits/judged.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
