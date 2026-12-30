# Peaks over a threshold

The fits and figures of chapter 5 of the extremes series in pyrox (`docs/xtreme/`): exceedances and the generalised Pareto distribution (GPD). Each page has its own script to fit, script to draw, drawing code and checks, and all of them share the storms, the priors and the law.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 5.1 The GPD on peaks over a threshold (`xev_gpd.md`) | `fit_gpd.py`, `draw_gpd.py`, `gpd.js`, `check_gpd.py` | `valencia-excess` |
| 5.2 Picking the threshold: mean residual life (`xev_picking_threshold.md`) | `choice.py`, `fit_choice.py`, `fit_rules.py`, `draw_picking.py`, `picking_threshold.js`, `check_choice.py` | `valencia-threshold` |
| 5.3 Return levels from a rate and a tail (`xev_rate_and_tail.md`) | `fit_rate.py`, `draw_rate.py`, `rate_and_tail.js`, `check_rate.py` | `valencia-return-levels` |
| 5.4 One model for both: the Poisson–GEV (`xev_poisson_gev.md`) | `fit_poisson_gev.py`, `draw_poisson_gev.py`, `poisson_gev.js`, `check_poisson_gev.py` | `valencia-poisson-gev` |

The data is the rain of every day in València from 1938 to 2025, from `../xev-valencia-wettest-day` (NOAA, GHCN-Daily). The line, the 99th percentile of all days, and the rule for what's one storm are those of `../xev-valencia-storms`, and so are the priors. The first figure is drawn like GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`).

What came out of 5.1:

- **The rain has a heavy tail.** 270 storms above 26.5 mm give a shape of 0.27 (0.16 to 0.41) and a scale of 19.2 mm (16.2 to 22.7).
- **The law moves with the line as it should, up to about 60 mm.** Fitted at 26.5 mm, it says 94 storms above 50 mm that go 36 mm further, and there are 95 that go 35 mm further. Above 100 mm it says 54 mm and they go 37.
- **An exponential misses the storm of 1956.** It expects 0.03 storms above 262 mm in 88 years, and the GPD 1.3 (0.4 to 2.9).
- **The storms alone don't choose the GPD.** On hidden years a gamma and a Weibull score as well (+2.9 ± 3.8 and +3.8 ± 3.1 nats), and they put the storm of 1956 three to eight times further away.

What came out of 5.2:

- **The answer follows the line.** The storm of 100 years is 323 mm (256 to 422) with the line at 5 mm and 231 mm (195 to 309) with the line at 60 mm.
- **The bend in the mean excess can be chance.** 28 % of the records from the law fitted at 5 mm get as low in their band somewhere.
- **No rule that picks one line works on all three made-up climates.** A line that's too low is wrong in 99 of 100 records when the law bends. Rules that look at the data hold the truth no more often than a fixed 26.5 mm.
- **A vote of all lines does**, weighted by what they say of the storms above 60 mm (Northrop et al., 2017): its 90 % range holds the truth in 90, 93 and 90 % of the records. For València it says 258 mm (199 to 386).

What came out of 5.3:

- **The tail makes the range, not the rate.** At 100 years, 294 mm (221 to 434), the rate alone gives a range of 19 mm and the tail alone one of 212 mm. At one year they share it.
- **The storms come as a Poisson process.** The variance of the yearly count is 1.02 times its mean, and 4 years have no storm, where 4.1 are expected.
- **The storm of 1956 comes once in 70 years**, or in 31 to 212.
- **Each half of the record predicts the other one**: all 14 counts are inside their 90 % range. Their storms of 100 years are still 52 mm apart.
- **You may take the rate as known from ten years on.** On made-up records the range then holds the truth in 87 to 90 %, and at one year in 77 %.

What came out of 5.4:

- **It's the model of 5.3 in other numbers.** Its likelihood is that of a Poisson count and a GPD, up to a constant, and the storm of 100 years is 295 mm (221 to 435).
- **Old yearly maxima go in without any weight.** The days since 1982 say 250 mm (185 to 394), and with the maxima of the 44 years before 274 mm (211 to 394).
- **Gaps make yearly maxima too low.** With 30 % of the days missing, the middle falls from 254 to 228 mm. With a mask the storms fall from 254 to 250.
- **As many blocks as storms makes NUTS twice as fast**: 67 independent draws from 1,000 gradients in place of 34, and a correlation of 0.13 in place of 0.79.
- **A line that moves with the season needs a law that does too.** From September to November there were 60 storms above 45 mm, where one law for the whole year expects 29 (19 to 39).

| File | What it is |
|---|---|
| `peaks.py` | The rain, the storms above a line, and the posterior of the GPD on a grid |
| `choice.py` | The fit at every line of a record, and the rules that choose between them |
| `figures.py`, `peaks.js` | What the figures of all pages share |
| `fits/<page>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-valencia-wettest-day reports/xev-valencia-peaks
pixi run dvc repro reports/xev-valencia-peaks/dvc.yaml
cp reports/xev-valencia-peaks/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Source of the days: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
