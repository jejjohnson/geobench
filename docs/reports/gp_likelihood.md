---
title: "Real data for the likelihoods of the moment-form GP"
short_title: "GP likelihoods (moment form)"
label: "report-gp-likelihood"
date: "2026-12-23"
---

```{note}
"The page" below is a teaching page on this form of the GP, which is not published here. The scripts are in `reports/gp-likelihood-toys/`, and the tables, saved fits and maps are tracked with DVC: `pixi run data-pull --recursive reports/gp-likelihood-toys` downloads them.
```

One real dataset gives a toy problem for every likelihood on the moment-form GP page: 149 Spanish weather stations, already pinned in the geobench repository. Keep the stations and the kernel fixed, and change only what is measured. The likelihood is then the only thing that changes from one example to the next.

Stations scattered over a map also suit the moment form itself, which works with the full covariance matrix between points. A time series does not, because the state-space form handles it at far lower cost.

```{warning}
Some dates in the Spanish data have the day and the month swapped, and the data here is kept as its archive published it. At 69 Catalan stations this affects January to June 2019, and at station `SPE00156270` January to June 2016. The faulty "8 March 2016" reading of the Student-t example is really the reading of 3 August 2016. None of the fits below was redone with corrected dates. The [state-space report](#report-gp-state-space) shows how the fault was found.
```

## Five targets, one per likelihood

| Likelihood | What is measured at each station | Column in `targets.csv` | Stations | Values |
| --- | --- | --- | --- | --- |
| Gaussian (the reference) | Mean daytime high, 2010 to 2019 | `mean_high_c` | 149 | 5.5 to 25.9 °C |
| Bernoulli | Did it rain 1 mm or more on 25 April 2017? | `wet_day` | 145 | 72 wet, 73 dry |
| Poisson | Days with 20 mm of rain or more in 2017 | `heavy_rain_days` | 118 | 1 to 26 days, mean 6.0 |
| GEV | Hottest reading of 2017 | `hottest_c` | 148 | 19.9 to 46.9 °C |
| Student-t | Daytime high on 8 March 2016, with one faulty reading left in | `one_day_high_c` | 149 | One reading is about 26 °C too warm |

```{figure} ../images/reports/likelihood/five_targets.webp
:label: fig-gp-likelihood-five-targets
:alt: Five maps of Spain with one dot per weather station, coloured by the target of each likelihood

The five targets, drawn from targets.csv. The red ring marks the faulty station.
```

The days and the year follow rules, so none was picked by looking at a map. 25 April is the day of 2017 closest to half wet, among days with at least 140 gauges. 8 March 2016 is the day with the largest single fault. 2017 is a year with a full summer at 148 of the 149 stations.

A sixth column, `hot_days` (days above 35 °C, May to September 2017), is there as an example of a poor choice for the Poisson. The trial results below say why.

## Where the data is and how to get it

The data is NOAA's GHCN-Daily, on an open bucket that needs no account. Cite Menne et al. 2012, [doi.org/10.7289/V5D21VHZ](https://doi.org/10.7289/V5D21VHZ). The readings are not in git. geobench holds the recipe that downloads and checks them, and all links below are at commit `152f763`.

| What | Where in geobench |
| --- | --- |
| Station list, download addresses, checksums, dates | [configs/records/spanish\_network.yaml](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/configs/records/spanish_network.yaml) |
| Download script | [scripts/fetch\_record.py](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/scripts/fetch_record.py) |
| Reader: positions in km, heights in m, ten-year means | [`read_network` in station.py](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/src/geobench/worlds/observers/station.py#L192) |
| Settings for the reader, with the six longitudes to correct | [configs/scenarios/spain\_mean\_high\_map\_v1.yaml](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/configs/scenarios/spain_mean_high_map_v1.yaml) |
| What geobench already measured on these stations | [docs/kb/results.md, section 18](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/docs/kb/results.md) |
| Worked example of a toy test on them | [docs/toy/walkthrough\_spain.md](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/docs/toy/walkthrough_spain.md) |

**The quick way.** The finished table is `reports/gp-likelihood-toys/targets.csv`. It has one row per station, with the corrected position (`east_km`, `north_km`), `height_m` and the target columns above. An empty cell means that the station did not have enough readings for that target.

**From scratch.** Run this in the root of a geobench checkout. The download took 8 seconds and both checksums matched.

```bash
pixi run python scripts/fetch_record.py spanish_network
# writes data/raw/spanish_network/stations.csv (36 MB) and ghcnd-stations.txt

uv venv /tmp/targets
uv pip install --python /tmp/targets/bin/python numpy pandas pyyaml jaxtyping
PYTHONPATH=src /tmp/targets/bin/python \
    reports/gp-likelihood-toys/build_targets.py targets.csv
```

The separate environment is there because geobench's own does not list pandas.

`stations.csv` has no header. Its columns are station, date, element (`TMAX` or `PRCP`), value, measurement flag, quality flag, source and time. Values are in tenths, so 208 means 20.8 °C. `read_network` returns only ten-year means, so anything daily or yearly has to come from this file, as `build_targets.py` does.

## Faults in the data to avoid

- **Six longitudes have the wrong sign.** The raw list puts these south-east coast stations west of Greenwich when they are east of it, which moves them by up to 140 km. The scenario file lists them under `west_not_east`, and `targets.csv` is already corrected.
- **Do not use 2019 for a single year or day.** From January to June 2019, 69 Catalan stations report only days 1 to 6 of each month, and those readings do not follow the rest of Spain. Most carry no quality flag. Their days and months are swapped: read that way, all 69 stations agree with the rest of Spain (median correlation 0.89, against −0.28 as dated). The effect on the ten-year mean high is small: 0.03 °C on average and 0.08 °C at most.
- **About half the stations (77) are in or around Catalonia.** A station hidden at random nearly always has a close neighbour, so the test is too easy. Hide whole 200 km squares as well.
- **Drop flagged readings, except in the Student-t example.** 197 of about 1.05 million rows failed one of NOAA's checks.

## What a trial fit gave

The GP beats a weighted average of the 12 nearest stations on every recommended target when whole squares are hidden. The table gives the typical error (RMSE) on hidden stations, and lower is better.

| Target and likelihood | Random stations: GP | Random stations: neighbours | 200 km squares: GP | 200 km squares: neighbours |
| --- | --- | --- | --- | --- |
| Mean high, Gaussian (°C) | 0.78 | 1.12 | 1.44 | 2.02 |
| Wet day, Bernoulli (probability) | 0.32 | **0.27** | 0.35 | 0.41 |
| Heavy-rain days, Poisson (days) | 3.3 | 3.5 | 3.5 | 5.6 |
| Hottest reading, GEV (°C) | 1.8 | 2.3 | 2.7 | 4.6 |
| Hot days, Poisson (days), the poor choice | 12.0 | 12.1 | 19.4 | **13.6** |

These fits used pyrox at commit `a17ed06`, a Matérn-5/2 kernel on position and height, and a mean that is a straight line in height. They used the Laplace approximation and the single best kernel, in five folds. They check that the data suits the likelihood. They are not the fully Bayesian treatment that the page teaches. The squares were laid out only one way, so average over several layouts before you publish a verdict.

- **Use a mean that depends on height.** With a constant mean, the first trial lost to the neighbours on the Gaussian target.
- **Wet day:** when a station has close neighbours, their share of wet gauges is hard to beat. The GP earns its place across gaps.
- **Heavy-rain days:** the Poisson is enough. A negative binomial, which allows extra spread, scored no better (log score −2.44 against −2.43 across squares).
- **Hot days:** these run from 0 at the coolest stations to 87 in the south. A log link extrapolates badly over that range, and a negative binomial only partly helps (17.1 days). This makes a good lesson on a likelihood that has the right type but the wrong shape.

To print any row again, run `python try_likelihoods.py targets.csv heavy_poisson squares`. The other cases are listed at the top of the script. It reads the saved fits and takes about ten seconds.

## Smooth maps of the predictions

Each row shows the prediction on a 4 km grid, how unsure it is, and the error at stations that were hidden. A dot that blends into the left-hand map is a station that the map reproduces. That map has seen those stations, so judge the prediction by the right-hand one. Mountains show because the model uses ground height.

```{figure} ../images/reports/likelihood/gaussian.webp
:label: fig-gp-likelihood-gaussian
:alt: Mean daytime high: predicted map, uncertainty, and error at hidden stations

Gaussian. The largest errors are in the Pyrenees, which come out too warm when their whole square is hidden.
```

```{figure} ../images/reports/likelihood/bernoulli.webp
:label: fig-gp-likelihood-bernoulli
:alt: Chance of rain on 25 April 2017: predicted map, uncertainty, and error at hidden stations

Bernoulli. The map finds the edge between the wet north-east and the dry south-west. The errors sit along that edge.
```

```{figure} ../images/reports/likelihood/heavy_poisson.webp
:label: fig-gp-likelihood-heavy-poisson
:alt: Days of heavy rain in 2017: predicted map, uncertainty, and error at hidden stations

Poisson. The wettest places, on the Basque coast and in the mountains, are predicted too dry when hidden.
```

```{figure} ../images/reports/likelihood/gev.webp
:label: fig-gp-likelihood-gev
:alt: Hottest reading of 2017: predicted map, uncertainty, and error at hidden stations

GEV. The map is the mean of the fitted law, not its upper limit. The southern mountains have few stations, so the map is least sure there.
```

## Extremes: use the GEV, and keep the Gumbel as a check

The GEV is the right likelihood for a yearly maximum, and the Gumbel is only its special case with shape ξ = 0. Fixing ξ = 0 assumes that temperature has no upper limit. These stations say otherwise: the fitted shape is about −0.28 with one maximum per station, and −0.16 with nine years pooled (2010 to 2018). A negative shape means a bounded upper tail.

The Gumbel's one advantage is that its log density is concave in the latent value, so Laplace and Newton steps are well behaved. The GEV keeps that advantage for −1 ≤ ξ ≤ 0, which covers these data:

```{math}
\frac{\partial^2 \log p}{\partial \mu^2} = \frac{1+\xi}{\sigma^2 t^2}\left(\xi - t^{-1/\xi}\right), \qquad t = 1 + \xi\,\frac{y-\mu}{\sigma} > 0
```

Put the scale and shape in `theta`. If they are closed over inside the function, they are never trained.

```python
import pyrox_gp as px
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution as GEV

# f (N,): the location at each station; one scale and one shape shared by all
gev = px.DistLikelihood(
    lambda f, th, d: GEV(loc=f, scale=th["scale"], shape=th["shape"]),
    theta={"scale": 1.4, "shape": -0.2},
)
post = prior.condition_nongauss(gev, y, strategy=px.LaplaceInference())
```

- **Share the scale and shape between stations.** One maximum per station says very little about the shape. For a firmer estimate, use 2010 to 2018, which gives about 1,300 values and still fits a dense matrix.
- **Keep the shape between −1 and 0.** With a positive shape, the curvature has the wrong sign over part of the range.
- **Mind the limit of the support.** Below ξ = 0, a location that puts a reading above the upper limit has zero probability and no gradient. Start the location near the data. Start the hyperparameter search from a wide law too: from one start, one fold in five never moved. Laplace and EP converged at ξ = −0.2, but posterior linearisation did not.
- **Check against the Gumbel.** The pyrox-xtreme GEV gives the same answer at ξ = 0 and at ξ = −10⁻⁹, so ξ = 0 is a clean test of the code.
- **Do not claim better predictions than a Gaussian.** With one maximum per station, plain Gaussian noise scored about the same (log score −2.20 against −2.23 across squares). The GEV beat the Gumbel (−2.26). What it adds is the tail: a shape and an upper limit.
- **The maxima are not independent.** 44 of 148 stations peaked on the same day, 3 August 2017. Conditional independence given the map is an approximation, and return levels will look too certain.

## Outliers: use EP with the Student-t

On 8 March 2016 station `SPE00156270`, at 2,247 m in the Pyrenees, reads 20.8 °C. Its height predicts −4.9 °C. The value is a copy of the station's reading for 3 August 2016, filed under the wrong date. With a Gaussian likelihood that one reading more than doubles the error at the seven stations around it. With a Student-t and EP the damage disappears.

| Likelihood and method | Error at all good stations (°C) | Error within 50 km of the fault (°C) | Folds converged |
| --- | --- | --- | --- |
| Gaussian, fault removed by hand | 1.32 | 2.05 | 10 of 10 |
| Gaussian, fault left in | 1.77 | 4.67 | 10 of 10 |
| Student-t with EP, fault left in | 1.35 | 1.98 | 10 of 10 |
| Student-t with posterior linearisation | 1.33 | 2.28 | 10 of 10 |
| Student-t with damped Laplace | 2.36 | 2.28 | 9 of 10 |

```{figure} ../images/reports/likelihood/student_t.webp
:label: fig-gp-likelihood-student-t
:alt: Three maps of Spain for 8 March 2016: Gaussian likelihood, Student-t likelihood, and their difference

One wrong reading (ringed) warms the Gaussian map by up to 8.8 °C along the high Pyrenees. It also shifts other high mountains, because the kernel links places of similar height. The Student-t map is not pulled.
```

The Student-t is not log-concave, so its curvature can be negative at an outlier, and Laplace struggles there. This is the example that justifies a section on choosing the inference method.

There is one real outlier, not several, and the kernel was held fixed in this test. With Laplace and a free kernel, several folds did not converge. The script is `try_student_t.py`, which runs in 30 seconds.

## Which form fits which data

Choose the form from the layout of the points and the kernel. The likelihood does not decide it: all five work in all four forms.

| Form | Fits best | Real example | Avoid when |
| --- | --- | --- | --- |
| 1. Moment (dense covariance) | Up to a few thousand scattered points in two or more dimensions, with any kernel | The Spanish stations | There are many points, since the cost grows as N³ |
| 2. Precision (sparse inverse) | Large maps, grids and meshes, with a Matérn kernel | A sea surface temperature field with cloud gaps | The kernel is squared exponential or rational quadratic, whose inverse is dense |
| 3. Spectral (basis functions) | Many points on a smooth field, with a stationary kernel | Sea level anomaly along altimeter tracks | The lengthscale is short compared with the domain, so many basis functions are needed |
| 4. State space (Kalman) | One ordered axis, such as time or depth, with gaps allowed | A tide gauge, the Florida Current transport, CO₂ at Mauna Loa | The points are scattered in space with no order |

There are three exceptions:

- **A short time series can still use the moment form.** The maths is valid for the 545 CO₂ values. The example just gives no reason to choose this form, so it belongs on the state-space page.
- **Scattered stations can use the precision form** through a mesh. That pays off once there are too many for a dense matrix.
- **Some kernels are only approximate in state space.** Half-integer Matérn kernels are exact. Squared exponential, rational quadratic and periodic kernels are truncated.

The ocean examples in the table are suggestions and were not run for this report.

## What is left to do

1. Put the Gaussian target on the page in place of the CO₂ series, and move CO₂ to the state-space page.
2. Add the Bernoulli, Poisson, GEV and Student-t targets, in that order. The first two are log-concave and simple, the third adds extra parameters, and the last breaks Laplace.
3. Run the fully Bayesian version of each one, averaging over kernels, and compare it with a long NUTS run. None of this has been run yet. The fitted lengthscale is about 300 km on a map 1,000 km wide, so the data only partly fixes the kernel and averaging should matter.
4. Report both ways of hiding stations, random and 200 km squares, next to the 12-neighbour average.

## Saved fits: read them, do not refit

Every fit in this report is saved in `reports/gp-likelihood-toys/fits/`: the kernel settings, the likelihood settings, the posterior weights and the held-out predictions. There are 154 fits in 3 MB. `saved_fits.py` predicts anywhere from a saved fit with numpy alone:

```python
from saved_fits import load, predict_latent

fit = load("fits/gev.all.0.npz")  # one fit to every station
# inputs (M, 3): east_km / 100, north_km / 100, height_m / 1000
mean, variance = predict_latent(fit, inputs)  # of the latent function
```

The two trial scripts read a saved fit when its file exists and run only what is missing. `spain_grid.npz` holds the ground heights, and `draw_maps.py` redraws every map in 6 seconds. `README.md` in the folder lists each file, each stored value and the package versions.

The files are in `reports/gp-likelihood-toys/`: `targets.csv`, `build_targets.py`, `try_likelihoods.py`, `try_student_t.py` and `five_targets.png`. The two trial scripts need pyrox-gp, pyrox-xtreme and pandas.
