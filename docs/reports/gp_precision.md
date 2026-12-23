---
title: "Real data for the precision-form GP"
short_title: "Precision-form GP"
label: "report-gp-precision"
date: "2026-12-23"
---

```{note}
"The page" below is a teaching page on this form of the GP, which is not published here. The scripts are in `reports/gp-precision-toys/`, and the tables, saved fits and maps are tracked with DVC: `pixi run data-pull --recursive reports/gp-precision-toys` downloads them.
```

The precision-form page stores a Gaussian field through its sparse inverse covariance. That pays off when there are thousands of readings on a map, too many for the dense matrix of the moment form. This report gives one real dataset of that kind for each likelihood, with where to find it, what is wrong with it, and a trial fit.

## Five targets, one per likelihood

| Likelihood | What is measured | File in `data/` | Readings | Values |
| --- | --- | --- | --- | --- |
| Gaussian (the reference) | Sea surface temperature in the Gulf Stream, seen by satellite between clouds on 25 May 2018 | `sst_clearest_pass.csv.gz` | 31,644 pixels | 8.0 to 26.5 °C |
| Bernoulli | Did a gauge collect 1 mm of rain or more on 23 May 2017? | `us_wet_day.csv` | 14,861 US gauges | 7,407 wet, 7,454 dry |
| Poisson | Days with 50 mm of rain or more in 2017 | `us_heavy_days_2017.csv` | 10,888 US gauges | 0 to 32 days, mean 2.2 |
| GEV | Hottest reading of 2017 | `us_hottest_2017.csv` | 6,485 US stations | 17.8 to 52.8 °C |
| Student-t | Highest temperature on 15 January 2017, with the broken thermometers left in | `us_faults_20170115.csv` | 3,978 US stations | 10 failed NOAA's checks, five of them by 11 to 37 °C |

Two layouts suit the precision form. The satellite pass is a grid with holes, so the latent field can sit on a grid of its own. The stations are scattered, so each one reads the field at the four grid points around it. The rain and heat targets are those of the [moment-form report](#report-gp-likelihood), with 40 to 100 times as many stations.

Rules pick the days, so none was chosen by looking at a map. 25 May is the clearest satellite pass of April and May 2018. 23 May 2017 is the day of that year closest to half wet, and 15 January is the day with the most grossly wrong thermometers.

## Where the data is and how to get it

**The quick way.** The finished tables are under `reports/gp-precision-toys/data/`. Positions are already in kilometres on a flat map (`east_km`, `north_km`).

**From scratch.** Neither archive needs an account. All geobench links are at commit `152f763`.

| Data | Source | What geobench already holds | Script that builds the table |
| --- | --- | --- | --- |
| Station readings | [NOAA GHCN-Daily](https://doi.org/10.7289/V5D21VHZ), open bucket `noaa-ghcn-pds` | The same archive for 149 Spanish stations: [spanish\_network.yaml](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/configs/records/spanish_network.yaml), [station.py](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/src/geobench/worlds/observers/station.py) | `build_us_stations.py` |
| Sea temperature | [AVHRR Pathfinder 5.3](https://doi.org/10.7289/v52j68xx), NOAA NCEI | The same box and year from another satellite: [gulf\_stream\_sst.yaml](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/configs/records/gulf_stream_sst.yaml), [results, section 19](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/docs/kb/results.md) | `fetch_pathfinder.py`, then `build_sst.py` |

```bash
cd reports/gp-precision-toys
curl -O https://noaa-ghcn-pds.s3.amazonaws.com/csv.gz/by_year/2017.csv.gz   # 173 MB
curl -O https://noaa-ghcn-pds.s3.amazonaws.com/ghcnd-stations.txt           # 11 MB
python build_us_stations.py 2017.csv.gz ghcnd-stations.txt data
python build_us_faults.py 2017.csv.gz ghcnd-stations.txt data

python fetch_pathfinder.py 201804 data/pathfinder_201804.npz                # 2 to 3 minutes a month
python fetch_pathfinder.py 201805 data/pathfinder_201805.npz
python build_sst.py
```

Neither dataset is pinned in geobench yet. The Gulf Stream record that is pinned there keeps every sixth pixel of MODIS, so at most 1,600 readings a day, which a dense matrix handles easily. Its server (`coastwatch.pfeg.noaa.gov`) also refused every connection on 23 December 2026. Pathfinder has all the pixels.

## Faults in the data to avoid

- **Satellite quality marks matter.** Keep quality 4 and 5 for a clean example. Quality 2 and 3 read about 0.2 to 0.4 °C too cold on 14 April, with some readings more than 1 °C too cold. Quality 1 is mostly cloud, and can be more than 20 °C wrong.
- **US rain gauges are read at different hours.** A "day" of rain ends when the observer looks. The wet-day table keeps only gauges read between 6 and 9 in the morning, so that they cover nearly the same 24 hours.
- **Rain gauges crowd around towns.** Half of them have another gauge within 6 km, so a gauge hidden at random is too easy to predict. Hide whole squares as well.
- **The hottest readings are not independent.** A fifth of the stations peaked in the five days from 19 to 23 July 2017. Any error bar on a return level will look too narrow.
- **The Pacific coast is a sharp edge.** Stations there peak near 30 °C while others 50 km inland pass 40 °C. These are the largest misfits, and they are real, not faults.
- **Snow and fire-weather stations differ from the rest.** The mountain snow network (`USS`) reads 1.7 °C cooler than its neighbours after a correction for height. The fire-weather stations (`USR`) scatter more.

## What the trial fits gave

The rival is the average of the 12 nearest readings, weighted by inverse square distance. For the two temperature targets on land it first removes a straight line in station height. Each model was fitted five times, each time with a different part of the readings hidden. The numbers are typical errors (RMSE) at the hidden readings, so lower is better.

| Target | What was hidden | GP | 12 neighbours | Overall mean | GP better in |
| --- | --- | --- | --- | --- | --- |
| Sea temperature, Gaussian (°C) | What the clouds of another day cover | **1.97** | 2.34 | 3.31 | 4 of 5 |
| Hottest reading, GEV (°C) | Squares of 200 km | **1.49** | 2.33 | 4.28 | 5 of 5 |
| High of 15 January, Student-t (°C) | A fifth of the sound stations, at random | **2.60** | 3.29 | 9.09 | 5 of 5 |
| Wet day, Bernoulli (chance) | Squares of 200 km | 0.341 | 0.343 | 0.501 | 2 of 5 |
| Heavy-rain days, Poisson (days) | Squares of 200 km | 2.04 | **1.95** | 2.66 | 2 of 5 |

**The temperature targets are clear wins.** The hottest reading needs two latent fields: one for the level, and one that multiplies the height of the station, so that the cooling per kilometre changes from place to place. With one field and a single line in height, the GP only ties with the neighbours (2.28 against 2.33 °C).

**The rain targets are ties, and need a score that judges probabilities.** For heavy rain the GP loses on squared error, because its predicted rate exp(η) overshoots deep inside a hidden square. Its forecast of the whole distribution is still better: the mean log score is −1.59, against −1.72 for a Poisson with the neighbours' rate. For the wet day the log scores are −0.375 and −0.381, a tie.

**The Student-t helps only near the faults.** Over all hidden stations it matches Gaussian noise (2.60 against 2.61 °C), since five gross faults among 3,978 readings barely matter. At the 90 sound stations within 100 km of one, the error is 2.12 °C with the Student-t and 2.40 °C with Gaussian noise. Removing the failed readings by hand gives 2.08 °C. The mean log score over all stations also improves, from −2.38 to −2.31.

**The GEV is no better than Gaussian noise at predicting the value.** Gaussian noise gives 1.45 °C on the same squares. One maximum per station says little about the tail, as in the moment-form report. The GEV is still the right choice for return levels, and its fitted shape is about −0.14.

**Do not trust the error bars far from data.** In one sea-temperature test the clouds hid the whole north of the map. The error there was 3.3 °C, and the 90 % intervals held only 54 % of the readings. For the hottest reading with Gaussian noise they held 91 %.

### Two examples that did not work

- **Satellite pixels spoiled by cloud, for the Student-t.** Cloud comes in patches, and a Student-t can reject a lone bad reading but not a whole cold patch. With every pixel of 14 April 2018 left in, it gave 0.64 °C, the same as Gaussian noise, and the 12 neighbours gave 0.53 °C.
- **Methane sources in the Permian basin, for the Poisson.** Counts in 5 km cells lose to the neighbours, 1.20 against 1.10 sources. The published table lists what the aircraft found, but not where it looked and found nothing.

A negative binomial fitted to the heavy-rain days came out almost Poisson (size about 140), so the Poisson is enough there.

## Smooth maps of the predictions

Each figure shows the readings and the predicted map. All but the last also show how unsure the map is, and the error where readings were hidden.

```{figure} ../images/reports/precision/sst_gaussian.webp
:label: fig-gp-precision-sst-gaussian
:alt: Four maps of Gulf Stream temperature: the clear readings, the prediction, its uncertainty and the errors

Sea surface temperature, 25 May 2018. The clouds of another day were laid over the map, and the model filled them in.
```

```{figure} ../images/reports/precision/hottest_gev.webp
:label: fig-gp-precision-hottest-gev
:alt: Four maps of the United States: observed hottest readings, the prediction, its uncertainty and the errors

The hottest reading of 2017. The Pacific coast has the largest errors. The faint dots in the uncertainty map come from the 60 km grid, not from the data. The model is a GEV whose location is a Gaussian process, with one scale (1.12 °C) and one shape (−0.14) for the whole country. The map shows the mean of that GEV. The uncertainty map covers the location only, not the spread of a single year's maximum.
```

```{figure} ../images/reports/precision/wet_bernoulli.webp
:label: fig-gp-precision-wet-bernoulli
:alt: Four maps of the United States: wet and dry gauges, the predicted chance of a wet day, its uncertainty and the errors

Chance of a wet day on 23 May 2017. The faint grid in the uncertainty map is the model's 50 km lattice.
```

```{figure} ../images/reports/precision/heavy_poisson.webp
:label: fig-gp-precision-heavy-poisson
:alt: Four maps of the United States: observed heavy-rain days, the predicted number, its uncertainty and the errors

Days with 50 mm of rain or more in 2017. The faint grid in the uncertainty map is the model's 50 km lattice.
```

```{figure} ../images/reports/precision/faults_student.webp
:label: fig-gp-precision-faults-student
:alt: Four maps of the United States: highs of 15 January 2017 with ten failed readings circled, the Student-t prediction, and how far the Gaussian and Student-t maps differ from the map without the failed readings

The high of 15 January 2017. With Gaussian noise the broken thermometers leave spots on the map, and with the Student-t they do not.
```

## What it costs, and one setting to avoid

The cost depends on the number of grid points of the latent field, not on the number of readings. These are times in pyrox-lgm 0.2.2 on four CPU cores, for one evidence and its gradient, after compiling. A search for the kernel needs a few dozen of them, so a whole fit took one to two minutes.

| Grid points | Seconds per evaluation |
| --- | --- |
| 400 | 0.005 |
| 1,600 | 0.03 |
| 6,400 | 0.22 |
| 25,600 | 1.9 |

The same satellite pass in the moment form would need a dense matrix of 31,644 × 31,644, which is 8 GB before anything is computed.

**Do not put the mean in `FixedEffects` on a large grid.** One such column took a 900-point grid from about 0.03 s to about 15 s per evaluation. The likely reason is that every reading touches that column, so it adds a dense row to the precision, and the banded factorisation that pyrox-lgm uses then stores almost everything. The precision-form page quotes 15 s per evaluation for its CO₂ example, which has five fixed effects, so it may be the same problem. The fits here pass the mean as `offset` instead: a constant, or a line in station height fitted by least squares. The price is that the uncertainty of the mean is left out.

**Choose the grid spacing from the range.** A spacing of about a tenth of the range was enough here: 50 km for rain, whose range is about 470 km. A 30 km grid for the same rain did not finish one fit in 8 minutes, against about 70 s at 50 km.

## Code for the two likelihoods pyrox-lgm lacks

Gaussian, Bernoulli and Poisson work directly with `lgm.inla`. The GEV and the Student-t need the help below.

**GEV.** With a negative shape there is a hottest possible reading, and the density is zero above it. Newton's method fails when a reading starts out above that limit. The fix is to continue the logarithm as a parabola just before the limit, which keeps the log density concave for shapes between −0.5 and 0. The full class, `GEV`, is in `fit_toys.py`.

```python
EDGE = 0.02

def log_gev(eta, y, scale, shape):          # one reading, -0.5 < shape < -0.01
    inside = 1.0 + shape * (y - eta) / scale
    safe = jnp.maximum(inside, EDGE)
    d = (inside - safe) / EDGE              # 0 unless the reading is near or past the limit
    t = jnp.log(safe) + d - 0.5 * d**2
    return -jnp.log(scale) - (1.0 + 1.0 / shape) * t - jnp.exp(-t / shape)
```

The search inside `lgm.inla` stops when one trial step reaches settings with no fit. `search` in `fit_toys.py` replaces it: it treats such a step as a wall and goes on.

**Student-t.** This log density curves the wrong way at an outlier, and `lgm.inla` did not converge with it. `fit_student.py` finds the same mode by repeating a Gaussian solve in which reading *i* gets its own weight:

```python
for step in range(200):
    P = Q + A.T @ diag(weight / s2) @ A       # still sparse and positive definite
    x = solve(P, A.T @ (weight / s2 * (y - level)))
    r2 = (y - level - A @ x) ** 2
    weight = (df + 1) / (df + r2 / s2)        # small for an outlier
    s2 = mean(weight * r2)
```

It fixes `df` at 4 and takes the kernel from the Gaussian fit to the same readings.

## What is left to do

- **Pin the data in geobench.** Neither the US stations nor Pathfinder has a record there yet. The recipe is [`add-toy-test`](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/.claude/skills/add-toy-test/SKILL.md).
- **Average over kernels.** These fits use the best single kernel, so their error bars leave out the uncertainty in the range and the variance. In pyrox-lgm, `lgm.inla` can average over a grid of settings.
- **Repeat with other hidden squares.** The squares were laid out one way only, so treat a difference of a few percent as a tie.
- **Check the slow `FixedEffects` in pyrox-lgm.** A sparse ordering that puts dense columns last should remove the cost. That has not been tested.

## The fits are saved: read them, do not refit

Every fit and every prediction at a hidden reading is in `reports/gp-precision-toys/fits/`. The folder's `README.md` lists what each file holds. Predicting anywhere needs numpy and scipy only:

```python
from saved_fits import load, predict_latent

fit = load("fits/wet_bernoulli.all.0.npz")
mean, sd = predict_latent(fit, place)         # place: east and north in km, one row per point
chance = 1 / (1 + np.exp(-mean))
```

`python draw_maps.py` redraws every map above from these files.
