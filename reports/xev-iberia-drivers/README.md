# What drives the extremes of Iberia

The fits and figures of chapter 7 of the extremes series in pyrox (`docs/xtreme/`): covariates in the parameters of a GEV. Each page has its own script to fit, script to draw, drawing code and checks, and all of them share the maps, the indices and the fit.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 7.1 Global warming as a covariate (`xev_warming.md`) | `fit_warming.py`, `draw_warming.py`, `warming.js`, `check_warming.py` | `iberia-warming-heat` |
| 7.2 The NAO and winter rain (`xev_nao_rain.md`) | `fit_nao.py`, `draw_nao.py`, `nao.js`, `check_nao.py` | `iberia-nao-rain` |
| 7.3 ENSO and the AMO (`xev_far_drivers.md`) | `fit_far.py`, `draw_far.py`, `far.js`, `check_far.py` | `iberia-far-drivers` |
| 7.4 Seasons as waves (`xev_harmonics.md`) | `fit_harmonics.py`, `draw_harmonics.py`, `harmonics.js`, `check_harmonics.py` | `valencia-monthly-waves` |
| 7.5 Which covariates? (`xev_which_covariates.md`) | `fit_which.py`, `draw_which.py`, `which.js`, `check_which.py` | `seville-which-index` |
| 7.6 The sea next door (`xev_local_sea.md`) | `fit_local_sea.py`, `fit_local_power.py`, `draw_local_sea.py`, `local_sea.js`, `check_local_sea.py` | `valencia-local-sea` |

The heat is that of `../xev-iberia-space-maxima` (E-OBS 34.0e, 997 cells of 0.25°). The first figure of a page is drawn like GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`), and the maxima against their driver like its plot of maxima against the warming.

What came out of 7.1:

- **In the cell of Madrid the hottest day of the year warms by 3.6 °C (2.8 to 4.3) for each degree of the globe.** The 100-year level is 44.2 °C in the climate of 2025, and 42.3 °C if the law stands still.
- **The law that stands still is wrong in both halves.** Its 10-year level is passed 0 times until 1987 and 9 times after.
- **The globe wins on hidden years by 23 nats, and the calendar by 25.** 76 years can't tell them apart. Only the globe can answer a question about a warmer world.
- **Fitted until 2000, the law that follows the globe is 21 nats better on the 25 years after it**, and it rises a bit too fast: 6 of 25 years are hotter than its typical year.
- **On made-up records with Madrid's trend** the range of today's level holds the truth in 90 % if the law follows the globe, and in 72 % if it stands still, which is 1.2 °C too low on average.
- **In 95 % of the cells the effect is clear**, 3.0 °C per degree in the middle one. The cells are worth about 20 independent places.

What came out of 7.2:

- **In the cell of Seville one unit of the NAO takes 22 mm (15 to 28) off the wettest five days of the winter**, a third of their mean. Hidden winters gain 11.5 nats. The effect is the same in both halves of the record.
- **The globe matters only next to the NAO:** −9 mm per °C by itself (−27 to 9), +17 mm (1 to 32) with the NAO in the model. The two have a correlation of 0.46. The gain is 1.6 nats, so this is a hint.
- **The 100-year level of any winter is 162 mm**, between those of a known index (194 at −2, 127 at +1) and near that of a law that stands still (174). The 13 winters with an index below −1 bring 55 % of the chance to pass it.
- **A forecast with a correlation of 0.6 keeps a third of the gain**, one with 0.4 next to nothing.
- **The longer the rain is added up, the more it follows the index:** −21 % for the wettest day, −32 % for five days, −47 % for the whole winter.

What came out of 7.3:

- **Of 52 tries (four seasons, thirteen lags) the Pacific passes for autumn rain only**, with a chance of 3 % if the whole search is counted. A search of this size finds something by chance in 53 % of the cases.
- **In Seville 1 °C in the Pacific of the summer means 15 mm (8 to 23) more in the wettest five days of the autumn.** But it is 23 mm until 1987 and 6 mm since, and a fit of the first half doesn't help in the second (−0.3 nats). In 77 % of the cells the effect is clear in the first half, in 5 % in the second.
- **The North Atlantic gets the credit of the globe:** +14 nats for the heat of Madrid by itself, −0.6 nats next to the globe.
- **54 % of made-up series that are as slow as the Atlantic gain more than 2 nats on hidden years**, against 2 % for noise, and 2 % next to the globe.

What came out of 7.4, on the wettest day of each month in Valencia (`../xev-valencia-wettest-day`, 1938 to 2025):

- **Three waves in the location and the scale are enough.** They gain 64 nats on hidden years over one law for all months, with 15 unknowns. Twelve separate laws gain 55, with 36 unknowns.
- **An October passes 214 mm (176 to 263) once in 100 years, a July 57 mm (46 to 73).** October alone would give 265 mm (182 to 428).
- **The product of the twelve months gives the year:** 301 mm (240 to 384) once in 100 years. One GEV of the yearly maxima gives 261 mm (204 to 377), and both run through the dots.
- **Dry months must be censored.** With the line at 1 mm in place of 5 mm the shape goes from 0.27 to 0.40, and the level of the year to 439 mm.
- **The autumn storms fit now:** 54 months from September to November passed 45 mm. One law expects 26 of them, the waves 59 (50 to 68).

What came out of 7.5, on the wettest five days of the winter in Seville and twenty indices:

- **LOO and WAIC from one fit agree with winters that were really left out**, to 0.2 nats for up to five indices. With all twenty LOO is 0.4 nats too high and WAIC 1.6, and LOO warns about 7 winters.
- **The NAO gains 12.6 nats (standard error 4.3), the AO 9.3 (3.6), and next to the NAO the AO gains nothing.** All twenty together gain 5.6. With a tight prior they gain 9.9.
- **Picking first and scoring later fools cross-validation.** Of 240 columns in random order the best one gains 2.1 nats on hidden winters if it was picked with all winters, and "helps" in 93 % of the records. Picked inside the folds it loses 3.0.
- **Hiding single values of a map fools it too.** Ten columns of random numbers gain 82 nats (38 to 212) in one law for 50 cells, and lose 183 (53 to 323) if whole winters are hidden. The NAO gains 285 and 282.

What came out of 7.6, on the wettest day of each September, October and November (1950 to 2025), against the sea off Valencia in the month before (38 to 42° N, 0 to 4° E, from what is usual in its month):

- **The gauge of Valencia can't tell:** +7 % rain for 1 °C (−8 to 23). On made-up records with a true effect of 7 %, 76 years at one gauge see it in 25 of 100. Four of five would take some 500 years.
- **22 gauges along the coast say +9 % (1 to 17)**, close to the 7 % of Clausius and Clapeyron. A month counts for 0.16, since one storm wets many gauges.
- **It isn't the globe or the lows in disguise:** +11 % (3 to 21) next to the globe, +10 % (1 to 18) with the days with a low as well. Shuffled years do as well in 4 % of the cases, if both tries (the month before, the same month) are counted.
- **It is no forecast:** −0.2 nats (standard error 2.4) on hidden years, and nothing in October alone (−12 to 14 %).
- **The sea as it is, with one mean for all three months, gives +5 % (2 to 8)**: narrow, and mostly the calendar: the usual sea of each month alone gives +4 % (0 to 8).
- **With the effect of the coast, 1 °C moves Valencia's 100-year day of the autumn from 306 to 334 mm.** The range at one sea is 222 to 460.
- **The other gauges can't be a prior for Valencia:** they had the same storms (the pushes of the years correlate at 0.54), so the product says ±0.039 where it is ±0.046.

| File | What it is |
|---|---|
| `fetch_data.py` | Gets the rain of E-OBS, the temperature of the globe and 21 monthly indices, by hand |
| `fetch_local_sea.py`, `sea.dvc` | Gets the monthly sea off Valencia (ERSST v5) and the wettest days of the AEMET gauges near the coast, by hand |
| `maps.py` | The data: cells, years, warming |
| `rain.py` | The rain of a season, and the indices over the same months |
| `scores.py` | The score of years that a fit did not see (7.3 to 7.5), and ranks |
| `laws.py` | A GEV that follows covariates, and its posterior: Newton's method to the top, and importance sampling round it, for a thousand records at once |
| `figures.py`, `drivers.js` | What the figures of all pages share |
| `fits/<page>.json`, `fits/<page>.npz` | Every number of a page, and its maps |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-iberia-space-maxima reports/xev-iberia-drivers \
    reports/xev-seven-cases reports/xev-valencia-rain-drivers reports/xev-valencia-wettest-day   # the last three for 7.6
pixi run dvc repro reports/xev-iberia-drivers/dvc.yaml
cp reports/xev-iberia-drivers/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

We acknowledge the E-OBS dataset and the data providers in the ECA&D project (https://www.ecad.eu). E-OBS is for research and education that isn't commercial. The temperature of the globe is NOAAGlobalTemp 6.1 (Vose et al., 2021), and the indices are those of NOAA's Physical Sciences Laboratory, Climate Prediction Center and National Centers for Environmental Information. The sea of 7.6 is NOAA's ERSST v5 (Huang et al., 2017) and OISST v2.1 (Huang et al., 2021), and its rain is from AEMET.
