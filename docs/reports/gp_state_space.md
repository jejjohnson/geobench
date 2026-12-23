---
title: "Real data for the state-space GP"
short_title: "State-space GP"
label: "report-gp-state-space"
date: "2026-12-23"
---

```{note}
"The page" below is a teaching page on this form of the GP, which is not published here. The scripts are in `reports/gp-state-space-toys/`, and the tables, saved fits and maps are tracked with DVC: `pixi run data-pull --recursive reports/gp-state-space-toys` downloads them.
```

Five real series from three records already pinned in the geobench repository give the state-space GP page one toy problem per likelihood. Each has a single time axis, which is what the Kalman filter needs. The four non-Gaussian ones can replace the page's simulated 60-point example.

This is the companion of the [report for the moment form](#report-gp-likelihood), which uses stations scattered over a map.

## Five series, one per likelihood

| Likelihood | What is measured | File in `series/` | Readings | Values |
| --- | --- | --- | --- | --- |
| Gaussian | Florida Current transport, each day, March 1982 to 2022 | `transport.csv` | 13,495 of 14,899 days | 17.1 to 45.2 Sv |
| Bernoulli | Did it rain 1 mm or more in Madrid? Each day, 1991 to 2020 | `wet_day.csv` | 10,856 of 10,958 days | 1,772 wet |
| Poisson | Days at 35 °C or more in Madrid, each year, 1920 to 2024 | `hot_days.csv` | 105 years | 0 to 46 days, mean 10.7 |
| GEV | Hottest reading of each year in Madrid, 1920 to 2024 | `hottest.csv` | 102 of 105 years | 33.2 to 40.7 °C |
| Student-t | Daily high at a Pyrenees station minus its neighbours, 2010 to 2018 | `station_gap.csv` | 3,129 of 3,287 days | 36 readings carry a wrong date |

- **The two long daily series are the reason to use this form.** The Gaussian one would need a 13,495 × 13,495 matrix in the moment form, 1.5 GB in double precision. The filter carries a state of 9 numbers instead.
- **The two yearly series are short.** The moment form would handle them just as well. They are here for their likelihoods.
- **CO₂ at Mauna Loa is already on the page**, so it is an extra here (`co2.csv`). The trial below adds the simple rivals that the page does not have.

The rain years are the World Meteorological Organization's 1991 to 2020 normal period, and 1 mm is its definition of a wet day.

## Where the data is and how to get it

The readings are not in git. geobench holds the recipe that downloads and checks them, from open servers that need no account. All links are at commit `152f763`.

| What | Where in geobench |
| --- | --- |
| Florida Current: addresses and checksums | [configs/records/florida\_current.yaml](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/configs/records/florida_current.yaml) |
| Madrid Retiro: address and checksum | [configs/records/madrid\_retiro.yaml](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/configs/records/madrid_retiro.yaml) |
| Pyrenees station and its neighbours | [configs/records/spanish\_network.yaml](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/configs/records/spanish_network.yaml) |
| Download script | [scripts/fetch\_record.py](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/scripts/fetch_record.py) |
| Reader of the transport | [`read_dated_transport` in cable.py](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/src/geobench/worlds/observers/cable.py#L13) |
| Reader of a station | [`read_station` in station.py](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/src/geobench/worlds/observers/station.py#L120) |
| What geobench already measured on them | [docs/kb/results.md](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/docs/kb/results.md), sections 12 and 23 (Florida Current), 13 (Madrid) and 18 (Spain) |

**The quick way.** The finished series are in `reports/gp-state-space-toys/series/`. Each row is one step of the time axis, with `date`, `t` (days or years) and `y`. An empty `y` was not measured. Pass it to pyrox as a masked step and do not fill it in.

**From scratch.** Run this in the root of a geobench checkout. Each download took a few seconds and every checksum matched.

```bash
for record in florida_current madrid_retiro spanish_network; do
    pixi run python scripts/fetch_record.py $record   # writes data/raw/<record>/
done

uv venv /tmp/series
uv pip install --python /tmp/series/bin/python numpy pandas jaxtyping statsmodels
PYTHONPATH=src /tmp/series/bin/python \
    reports/gp-state-space-toys/build_series.py .   # writes series/ beside the script
```

The CO₂ series is not in geobench. It ships with the Python package statsmodels (`sm.datasets.co2`): 2,284 weeks from 1958 to 2001, 59 of them missing.

**What to cite.** The transport is from NOAA's Western Boundary Time Series, whose accession numbers are in the record file. The stations are GHCN-Daily, Menne et al. 2012, [doi.org/10.7289/V5D21VHZ](https://doi.org/10.7289/V5D21VHZ). The CO₂ is Keeling and Whorf 2004.

## Faults in the data to avoid

- **Some Spanish dates have the month and the day swapped.** A reading filed under 8 March 2016 belongs to 3 August 2016. At station `SPE00156270` this affects January to June 2016: all 36 readings that can be tested are exact copies of the reading on the swapped date.
- **The same fault explains 2019.** From January to June 2019, 69 Catalan stations report only days 1 to 6 of each month. Read as dated, they run against the rest of Spain (median correlation −0.28). With month and day swapped they agree with it (0.89), at all 69 stations. The [moment-form report](#report-gp-likelihood) uses the same stations.
- **What to do about it.** Leave out January to June 2019 at those 69 stations, and January to June 2016 at `SPE00156270`. NOAA's quality flags catch only some of these readings. `check_dates.py` repeats the test.
- **The Florida Current has a hole of 605 days** from 23 October 1998, and 15 gaps of 15 days or more in all. Nothing can fill the long one, so do not score it.
- **The early 1990s cable readings are rougher.** Day-to-day jitter is about twice that of other years from 1991 to 1998. The model assumes one noise level for all years. From 2000 on, a flag of 1 marks 437 days that NOAA estimated without its usual filter; the reader keeps them.
- **Madrid's hottest reading is empty for 1936, 1937 and 1939**, when fewer than 350 days were read.

## What a trial fit gave

The GP wins six of the ten tests below, most firmly on the Florida Current. It loses to a ten-year mean when a whole decade is hidden, and to the two days beside it on single rain days. The table gives the typical error (RMSE) on hidden readings, and lower is better. Bold marks the best in each row.

| Series | What was hidden | GP | Best simple rival | The rival |
| --- | --- | --- | --- | --- |
| Transport (Sv) | Single days | **0.62** | 0.74 | Straight line across the gap |
| Transport (Sv) | Blocks of 10 days | **2.05** | 2.16 | Straight line |
| Transport (Sv) | Blocks of 30 days | **2.56** | 2.75 | Straight line |
| Wet day (probability) | Single days | 0.337 | **0.331** | Share of wet days for that season and the two days beside it |
| Wet day (probability) | Blocks of 10 days | **0.360** | 0.364 | The month's share of wet days |
| Hot days (days) | A fifth of the years | 6.95 | **6.88** | Mean of the ten nearest years |
| Hot days (days) | Whole decades | 8.3 | **7.8** | Mean of the ten nearest years |
| Hottest reading, GEV (°C) | A fifth of the years | **1.22** | 1.34 | Mean of the ten nearest years |
| Hottest reading, GEV (°C) | Whole decades | 1.52 | **1.42** | Mean of the ten nearest years |
| CO₂ (ppm) | 1990 to 2001, from data to 1989 | **1.04** | 1.22 | The last year again, plus the recent growth |

- **Transport:** the GP wins in all five draws at each gap length. Its 90 % band holds 92 to 93 % of the hidden days.
- **Wet day:** the edge over the month's share at 10 days is small, and it holds in three draws of five. Rain in Madrid is forgotten within about five days.
- **Hot days:** the errors tie, but the GP knows how unsure it is. Its log score is −3.0 against −4.0 for a Poisson around the ten-year mean (higher is better), and −3.4 against −5.0 on whole decades.
- **CO₂:** this is one stretch of time, so one win is weak evidence. The 90 % band holds 99 % of the hidden weeks, so it is too wide.

**Do not use the yearly series to forecast.** Fitted to 2009 and carried on to 2024, the GP loses on both: 20.6 hot days against 16.9 for the last ten years' mean, and 2.8 °C against 2.2 °C. A stationary kernel falls back to the century's mean, and Madrid kept warming. Give the mean a warming term first.

These fits used pyrox at commit `a17ed06`, Laplace sites for the non-Gaussian likelihoods, and the single best kernel. They check that the data suits the likelihood. They are not the fully Bayesian treatment that the page teaches.

## Smooth curves of the predictions

Each figure shows the smoothed curve and its 90 % band. Grey readings were seen by the fit and orange ones were hidden from it, except in Figure 5. Judge a prediction by the orange readings.

```{figure} ../images/reports/state-space/transport.webp
:label: fig-gp-state-space-transport
:alt: Florida Current transport: forty years of daily readings, and a close view of thirty hidden days

Gaussian. Inside the hidden block the curve returns to its usual level within days and the band opens. The straight line starts from a low day and stays low.
```

```{figure} ../images/reports/state-space/wet_day.webp
:label: fig-gp-state-space-wet-day
:alt: Chance of rain in Madrid over two years, and a close view with ten-day blocks hidden

Bernoulli. Marks at the top are wet days and marks at the bottom are dry days. Wet spells lift the chance, and it fades back to the season inside a hidden block.
```

```{figure} ../images/reports/state-space/hot_days.webp
:label: fig-gp-state-space-hot-days
:alt: Days at 35 degrees or more in Madrid each year, fitted to every year and with each decade hidden

Poisson. The line is the slow part of the rate, and the band is for a single year's count. On the right, each decade is predicted from the other years, so the curve restarts at every grey line. The 2020s were not hidden in this test.
```

```{figure} ../images/reports/state-space/hottest.webp
:label: fig-gp-state-space-hottest
:alt: Hottest reading of each year in Madrid, fitted to every year and with each decade hidden

GEV. The line is the mean of the fitted law, not its upper limit. The curve bends every few years because the fitted lengthscale is only about four years.
```

```{figure} ../images/reports/state-space/station_gap.webp
:label: fig-gp-state-space-station-gap
:alt: A Pyrenees station minus its neighbours, with a Gaussian and a Student-t likelihood

Student-t. The orange readings carry a wrong date. The Gaussian curve follows them, by up to 21 °C, and the Student-t curve does not. The band here is for the curve, not for a new reading.
```

```{figure} ../images/reports/state-space/co2.webp
:label: fig-gp-state-space-co2
:alt: Weekly CO2 at Mauna Loa, fitted to 1989 and carried on to 2001

CO₂, the extra. The curve is fitted to 1989 and carried on for twelve years.
```

## Notes for each likelihood

### The kernels, and how large the state is

| Series | Kernel | State size |
| --- | --- | --- |
| Transport | Matérn-3/2 (3 days) + Matérn-1/2 (85 days) + yearly wave | 9 |
| Wet day | Matérn-1/2 (5 days) + yearly wave | 7 |
| Hot days | Matérn-3/2 (4 years) + Matérn-1/2 (fixed at 0.2 years) | 3 |
| Hottest reading | Matérn-3/2 (4 years) | 2 |
| Station minus neighbours | Matérn-3/2 (55 days) + Matérn-1/2 (1 day) | 3 |
| CO₂ | Matérn-5/2 trend + Matérn-1/2 × periodic + Matérn-3/2 | 15 |

The lengthscales in brackets are the fitted ones, with every reading in (for the station, with the wrong dates removed). The transport fit takes 30 seconds on one core and the rain fit one to two minutes.

### Poisson: give each year its own jump

Hot days come in spells, so the counts spread more than a Poisson allows. The short Matérn piece adds an independent jump to each year's log rate, which absorbs that. The curve to show is the slow piece alone.

Days of 10 mm of rain or more, counted by month, are a poor choice (`heavy_rain.csv`). The counts are nearly Poisson, but one month says nothing about the next. The GP only relearns the seasonal wave: 1.34 days against 1.33 for the month's own mean.

### Extremes: GEV, with a moving location

- **The shape is negative.** It is −0.27 with every year in, and −0.12 to −0.40 when a fifth of the years is hidden. The Spanish map gave −0.28.
- **The location has to move.** One fixed GEV fitted to 2009 gives three of the next fifteen summers a probability of zero, because they passed its upper limit. That is the clearest lesson in this series.
- **Do not claim better predictions than a Gaussian.** With one value a year, Gaussian noise on the same moving curve scores slightly better (log score −1.60 against −1.67). The GEV adds the tail and its upper limit.
- **Put the scale and shape in `theta`**, or they are never trained:

```python
import jax.numpy as jnp
import pyrox_gp as px
from pyrox_ssm import LaplaceMarkovInference, MarkovGPPrior, MaternSDE
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution as GEV

# year (N,), y (N,) with NaN where not measured; f is the location in each year
prior = MarkovGPPrior(MaternSDE(2.1, 3.7, order=1), year, mean_fn=lambda t: 0.0 * t + 36.8)
gev = px.DistLikelihood(
    lambda f, th, d: GEV(loc=f, scale=th["scale"], shape=th["shape"]),
    theta={"scale": 0.92, "shape": -0.27},
)
post = prior.condition_nongauss(gev, y, strategy=LaplaceMarkovInference(), mask=~jnp.isnan(y))
```

### Outliers: the Student-t ignores the wrong dates

Station `SPE00156270` minus the mean of its neighbours stays near zero, within about 1.3 °C. The 36 readings with swapped dates reach +28.7 °C. The table shows how far each curve strays, from January to June 2016, from the curve fitted with those readings removed.

| Likelihood and method | Typical error (°C) | Worst day (°C) |
| --- | --- | --- |
| Gaussian | 6.26 | 20.9 |
| Student-t with EP | 0.66 | 2.2 |
| Student-t with posterior linearisation | 0.69 | 2.1 |
| Student-t with damped Laplace | 0.75 | 2.8 |

- **The kernel is held at the clean fit**, so that only the likelihood changes. The Student-t has 4 degrees of freedom and the same noise variance.
- **Do not fit the kernel with the faults in.** With a Gaussian likelihood the error rises to 9.9 °C, because the slow piece grows to explain the wrong dates. With the Student-t and EP, the short piece grew instead, and the search was stopped before it finished.
- **EP is best on typical error, but not by much.** All three methods converged here. On the moment-form map, Laplace did not always.
- **The faults come in runs of six days**, so they are not independent, as the model assumes. No good reading exists inside that half-year, which is why the clean curve is the reference and not a hidden reading.

## What is left to do

1. Put the four non-Gaussian series on the page in place of the 60-point toy, and the transport beside CO₂ as the long record that shows the linear cost.
2. Run the fully Bayesian version of each, averaging over kernels. None of this has been run. The two yearly series are where it should matter most, since a hundred values barely fix the kernel.
3. Add a warming term to the mean of the yearly series before any forecast. The global temperature that geobench uses for this comes with the `madrid_retiro` download.
4. Treat transport and rain as the test of speed: time NUTS on the filter's evidence at 13,495 steps.

## Saved fits: read them, do not refit

Every fit in this report is saved in `reports/gp-state-space-toys/fits/`: the state-space matrices, the likelihood settings, the sites, the smoothed curve and the hidden-reading predictions. There are 132 fits in 18 MB, and all converged. `saved_fits.py` predicts at any time with numpy and scipy alone, and it matches pyrox on the seven fits checked:

```python
from saved_fits import load, predict_latent

fit = load("fits/hottest.all.0.npz")  # one fit to every reading
mean, variance = predict_latent(fit, times)  # of the latent curve, at sorted times
```

| File | What it does |
| --- | --- |
| `try_series.py` | The fits. It reads a saved fit when the file exists and runs only what is missing |
| `compare.py` | Prints the log scores, the band checks and the wrong-date table |
| `draw_series.py` | Redraws every figure in seconds |
| `check_dates.py` | Repeats the test for swapped dates |
| `README.md` | Lists each file, each stored value and the package versions |
