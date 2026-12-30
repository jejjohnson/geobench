# Seville's fits

The fits and figures of chapter 6 of the extremes series in pyrox (`docs/xtreme/`): fitting and checking. Each page has its own script to fit, script to draw, drawing code and checks. All of them use the hottest day of each year in Seville (72 years), and the law, the priors and the axis of chapter 4's report, [`xev-three-tails`](../xev-three-tails/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 6.1 Maximum likelihood with JAX (`xev_likelihood.md`) | `fit_likelihood.py`, `draw_likelihood.py`, `likelihood.js`, `check_likelihood.py` | `seville-way-up` |
| 6.2 A Bayesian GEV in NumPyro, priors on ξ (`xev_shape_prior.md`) | `fit_shape_prior.py`, `draw_shape_prior.py`, `shape_prior.js`, `check_shape_prior.py` | `seville-shape-priors` |
| 6.3 QQ, PP and return-level plots (`xev_diagnostic_plots.md`) | `fit_diagnostic_plots.py`, `draw_diagnostic_plots.py`, `diagnostic_plots.js`, `check_diagnostic_plots.py` | `seville-fit-checks` |
| 6.4 L-moments for short records (`xev_l_moments.md`) | `fit_l_moments.py`, `draw_l_moments.py`, `l_moments.js`, `check_l_moments.py` | `seville-l-moments` |

## What it says

**6.1 Maximum likelihood**

- **The most likely law** is a location of 41.79 ± 0.22 °C, a scale of 1.66 ± 0.15 °C and a shape of −0.26 ± 0.07 (one standard error).
- **Four ways to get there.** 78 % of random starts allow the record at all. From those, Newton's method with exact derivatives, positive curvature and shorter steps always arrives, BFGS in 98 % of cases, and Newton's method as it comes in 1 %.
- **One year decides much of the shape.** Without 1995 (46.6 °C) it is −0.33, and the 100-year level 45.7 °C instead of 46.2.
- **Short records.** With 30 made-up years the shapes scatter by ±0.16 and the error bar says ±0.14, so a 90 % range holds the truth 87 % of the time. With 15 years, 5 % of the records of heat have no most likely law.

**6.2 Priors on the shape**

- **A flat prior has an opinion.** For a place with ordinary summers like Seville's it gives a 100-year level above 60 °C a chance of 34 %.
- **The rest of Iberia knows the shape of heat.** The most likely shapes of 842 cells far from Seville scatter by 0.08 around −0.24, hardly more than the noise of 76 years. The prior takes all of the scatter, N(−0.24, 0.08²).
- **On 15 made-up years of heat** that prior is off by 0.7 °C in a typical record, and a flat one by 1.2 °C. For rain the same prior misses the true level in 63 % of the records.
- **On hidden years of the 842 cells**, with a prior learned from 20 years, it scores best of five.

**6.3 QQ, PP and return-level plots**

- **A band for each rank by itself is too strict.** 92 % of the records from the right law leave it somewhere. The band here holds 90 % of them with all their years, and knows that the law was fitted.
- **The textbook limit of the KS test is too kind.** For a fitted law it raised the alarm in none of 2,000 good records, instead of in 5 %.
- **What the plots see, and what they don't.** A typo, two seasons and a stuck thermometer show. A Gumbel stays inside the band although its 100-year level is 2.8 °C higher. Comparing the two likelihoods does tell them apart (a gain of 8.4, 0.4 % by luck). A trend of 3 °C is invisible until the years are drawn in their order.

**6.4 L-moments for short records**

- **One odd year moves them little.** With 60 °C as the hottest year, the skewness of Seville goes from 0.07 to 3.95 and the L-skewness from 0.02 to 0.18.
- **They always answer.** With 10 years the likelihood has no top in 16 % of the records of heat, and L-moments give a law for all of them.
- **On short records they're as good or better.** With 15 years of heavy tails the typical error of the 100-year level is 4.3 against 5.7. With 72 years the two are equal.
- **A prior that fits the variable beats both**, and L-moments have no place for one.
- **They don't look at the record.** In about 2 % of the records of heat, the law forbids its own hottest year.

| File | What it is |
|---|---|
| `shared.py` | The likelihood, and a fit by Newton's method that runs on thousands of records at once |
| `pages.py`, `fits.js` | What the figures of all pages share |
| `fits/<page>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day reports/xev-seville-fits
pixi run dvc repro reports/xev-seville-fits/dvc.yaml
cp reports/xev-seville-fits/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Source of the days: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
