---
title: "Real data for the spectral form of the GP"
short_title: "Spectral-form GP"
label: "report-gp-spectral"
date: "2026-12-23"
---

```{note}
"The page" below is a teaching page on this form of the GP, which is not published here. The scripts are in `reports/gp-spectral-toys/`, and the tables, saved fits and maps are tracked with DVC: `pixi run data-pull --recursive reports/gp-spectral-toys` downloads them.
```

Three real ocean datasets give a toy problem for every likelihood on the spectral-form GP page. Each has a smooth field and more readings than basis functions, which is where this form pays off. The GP beats an average of nearby readings on all five targets when whole pieces are hidden, by 2% for sea level and up to 40% for the others.

The spectral form writes the field as a sum of sine waves on a box and learns one weight per wave. That suits El Niño's bulge in sea level, which a few hundred waves can draw. It does not suit a map of single eddies, which needs thousands.

## Five targets, one per likelihood

| Likelihood | What is measured | Table and column | Rows N | Functions M |
| --- | --- | --- | --- | --- |
| Gaussian (the reference) | Sea level above normal along Jason-2's passes over the tropical Pacific, 11 October to 9 December 2015 | `tracks.csv`, `sla_cm` | 12,345 | 792 |
| Student-t | The same sea level, one reading per 200 km that nobody has checked | `tracks.csv`, `raw_cm` | 14,156 | 792 |
| Bernoulli | Did the radar meet rain at that reading? (825 yes) | `tracks.csv`, `rain` | 14,268 | 792 |
| Poisson | Births of tropical storms per one-degree cell of the western North Pacific, 1980 to 2024 (1,136 births) | `storms.csv`, `births` | 2,398 | 384 |
| GEV | Hottest day of each year, 2005 to 2024, at 448 places in the subtropical Atlantic | `hottest_sea.csv`, `hottest_c` | 8,960 | 192 |

Every model also has a constant, and the GEV one has an offset for each year. Three targets share the same satellite passes, so only the likelihood changes between them.

## Where the data is and how to get it

**The quick way.** The finished tables are in `reports/gp-spectral-toys/`. Positions for the model are the columns `x_1000km` and `y_1000km`.

**From scratch.** No account is needed. The raw files are about 330 MB, so keep the tables, which are under 3 MB.

```bash
cp reports/gp-spectral-toys/{download.sh,passes.txt,build_targets.py} .
sh download.sh                  # writes raw/
python build_targets.py raw     # writes the three tables
```

| Data | Source | Cite |
| --- | --- | --- |
| Jason-2 GDR-D, reduced one-second files, cycles 268 to 273 | [NOAA NCEI folder](https://www.ncei.noaa.gov/data/oceans/jason2/gdr_d/gdr_ssha/) | [NCEI Accession 0043269](https://accession.nodc.noaa.gov/43269) |
| IBTrACS v04r01, western Pacific table | [NOAA NCEI folder](https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/) | [doi.org/10.25921/82ty-9e16](https://doi.org/10.25921/82ty-9e16) |
| OISST v2.1 daily sea surface temperature | [NOAA bucket on AWS](https://registry.opendata.aws/noaa-cdr-oceanic/) | [Huang et al. 2021](https://doi.org/10.1175/JCLI-D-20-0166.1) |

**In geobench.** None of the three is pinned in the repository yet. These are the parts to reuse, at commit `152f763`:

| What | Where in geobench |
| --- | --- |
| Download script that checks each file | [scripts/fetch\_record.py](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/scripts/fetch_record.py) |
| The same OISST product in a Gulf Stream box, 2012 to 2019 | [configs/records/gulf\_stream\_sst.yaml](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/configs/records/gulf_stream_sst.yaml) |
| Gridded sea level in that box | [configs/records/gulf\_stream\_height.yaml](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/configs/records/gulf_stream_height.yaml) |
| Reader for those maps | [`read_daily_maps` in gridded.py](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/src/geobench/worlds/observers/gridded.py#L65) |
| The kernellib commit used here | [pyproject.toml, line 157](https://github.com/jejjohnson/geobench/blob/152f7636c99293e48c3fc82289d55211dfd5def8/pyproject.toml#L157) |

The Gulf Stream box was not used for two reasons. Its yearly maxima vary about three times more in the front than in its calmest parts, so one shared scale does not fit. Its sea level is also a finished map, not readings. The server behind both records (NOAA CoastWatch) refused connections on the day of this report.

## Faults in the data to avoid

- **The quality flags in the Jason-2 files are empty.** Use the usual limits on each correction instead. They are in `build_targets.py`, and `sla_cm` has passed them.
- **919 of the 14,156 unchecked readings fail those limits.** 84% of them carry the rain flag, and the worst reads −579 cm. They are left in `raw_cm` on purpose, for the Student-t.
- **Neighbouring readings share their errors.** At 30 km spacing, eddies and radar errors are not independent noise, and a first fit to one ten-day cycle lost to the neighbours (5.9 against 4.8 cm). The table therefore averages over 200 km.
- **Ten days of passes are not enough.** One cycle is too rough for a smooth kernel, and the GP lost there too (4.3 against 4.0 cm). Six cycles average the eddies away.
- **Storm cells differ in sea area.** Pass the log of `sea_area` as an offset. Cells with under 30% sea are left out, which drops one birth.
- **OISST is itself an interpolated map.** It is smoother than the sea, and nearby cells repeat each other. The table keeps one cell per degree.

## What a trial fit gave

Whole pieces were hidden in five folds: satellite passes, 10° squares for the storms, and 5° squares in every year for the hottest sea. The rivals are averages of the 12 or 50 nearest readings. Lower is better.

| Target and score | GP | 12 nearest | 50 nearest | Overall mean |
| --- | --- | --- | --- | --- |
| Sea level, error of the two-month average (cm) | **1.97** | 2.02 | 2.08 | 12.6 |
| Unchecked sea level, Student-t, error against checked averages (cm) | **2.36** | 4.93 | 3.91 | — |
| Rain, minus the log score | **0.207** | 0.246 | 0.227 | 0.221 |
| Storm births in a 5° box over 45 years, error (births) | **4.8** | 8.6 | 8.0 | 13.5 |
| Hottest day, error of the 20-year average (°C) | **0.10** | 0.15 | 0.16 | 0.49 |

These fits use a Matérn-5/2 kernel, the sine basis from kernellib and the single best kernel. The Gaussian evidence is exact, and the others use Laplace on the weights. They check that the data suits the form. They are not the fully Bayesian treatment that the page teaches.

- **Sea level is nearly a tie at 792 functions.** The next section shows that more functions widen the lead. About 1.8 cm of the 1.97 is noise in the check itself, because each place has only about six readings.
- **Do not hide sea level readings at random.** The satellite repeats its path every ten days, so the other visits give the answer away, and the neighbours win (1.0 against 1.5 cm).
- **The rain map is too smooth.** It wins on the chance given to each reading. For the share of rain in 6° by 4° boxes, the 50 nearest readings are closer (0.022 against 0.031).
- **Storm births need no extra spread.** A negative binomial scored the same as the Poisson (−0.710 against −0.709).
- **The hottest-sea map is a law for a typical year.** To fill in one given year, the same year's neighbours are better (0.28 against 0.40 °C), because each year has its own pattern.

## How many basis functions are enough

This is the choice that only the spectral form asks for, and sea level shows it well. With too few functions the map is blurred and loses to the neighbours.

| Functions, east × north | Error on hidden passes (cm) | Log evidence | Noise fitted (cm) |
| --- | --- | --- | --- |
| 9 × 6 = 54 | 3.30 | −37,934 | 5.2 |
| 14 × 9 = 126 | 2.74 | −37,113 | 4.8 |
| 20 × 13 = 260 | 2.32 | −36,570 | 4.5 |
| 27 × 17 = 459 | 2.09 | −36,290 | 4.4 |
| 36 × 22 = 792 | 1.97 | −36,157 | 4.3 |
| 50 × 31 = 1,550 | 1.88 | −36,106 | 4.2 |

The neighbours' best is 2.02 cm. Here the highest frequency times the lengthscale had to pass about 5 before the GP won:

```{math}
\omega_M \, \ell = \frac{M_d \, \pi}{2 L_d} \, \ell_d \gtrsim 5 \qquad \text{in each direction } d
```

- **Check it after the fit, not before.** With too few functions the fitted lengthscale grows to match the basis, so the rule can look satisfied when it is not. Raise M until the evidence stops climbing.
- **The cost depends on M, not N.** For the Gaussian, one pass over the 12,345 rows gives an M × M matrix, and the kernel search never touches the rows again. The whole search took 8 seconds at 792 functions and 25 at 1,550. A dense covariance would hold 152 million numbers.
- **Keep the box wider than the data.** The storm and hottest-sea boxes have margins shorter than the fitted east–west lengthscale. In a wider box with about twice the functions, the log score improved by 0.002 for storms and 0.005 for the hottest sea. No verdict changed.

## Smooth maps of the predictions

Each figure shows the prediction, how unsure it is, and the error where the data was hidden. Judge the prediction by the last panel, because the first map has seen the dots drawn on it.

```{figure} ../images/reports/spectral/sla_gaussian.webp
:label: fig-gp-spectral-sla-gaussian
:alt: Sea level over the tropical Pacific in late 2015: predicted map, uncertainty, and error on hidden passes

Gaussian. El Niño's warm water raises the central and eastern equatorial Pacific by about 30 cm. The largest errors cluster near 5°N, 145°W, probably over an eddy or wave too fine for the basis.
```

```{figure} ../images/reports/spectral/rain_bernoulli.webp
:label: fig-gp-spectral-rain-bernoulli
:alt: Chance of rain over the tropical Pacific: predicted map, uncertainty, and error on hidden passes

Bernoulli. The map finds the rain band north of the equator and the dry south-east. Single boxes inside the band are rougher than the map.
```

```{figure} ../images/reports/spectral/births_poisson.webp
:label: fig-gp-spectral-births-poisson
:alt: Births of tropical storms in the western North Pacific: predicted rate, uncertainty, and error on hidden squares

Poisson. Storms are born most often in the South China Sea and east of the Philippines. The errors are largest on both sides of Luzon, where the rate changes fastest.
```

```{figure} ../images/reports/spectral/hottest_gev.webp
:label: fig-gp-spectral-hottest-gev
:alt: Hottest day of the year in the subtropical Atlantic: predicted map, uncertainty, and error on hidden squares

GEV. The map is the mean of the fitted law, not its upper limit. The errors come in patches, which shows that neighbouring places are not independent.
```

## Extremes: the GEV earns its place here

With 20 years at each place, the GEV beats both rivals in log evidence and on hidden squares. On the 149 Spanish stations of the [moment-form report](#report-gp-likelihood), with one maximum each, it only tied with Gaussian noise.

| Likelihood | Log evidence | Log score on hidden squares (higher is better) |
| --- | --- | --- |
| GEV | **−4,213** | **−0.504** |
| Gaussian | −4,258 | −0.512 |
| Gumbel (shape fixed at 0) | −4,349 | −0.519 |

- **The tail is bounded.** The fitted shape is −0.13 and the scale 0.35 °C, which puts the upper limit 2.7 °C above the location. The shape was searched between −0.49 and −0.01.
- **Start the search from the data.** From a flat start some reading lies above the upper limit, the likelihood is zero there and the search never moves. The script starts from a least-squares fit.
- **The map is too sure of itself.** After removing each year's offset, the 448 places vary like about 7 independent ones. The likelihood treats them as independent, so the 0.03 °C of uncertainty on the map is too small.

## Outliers: a real case for the Student-t

The unchecked sea level has 58 readings more than 60 cm from the middle value, spread over the whole basin. The table compares the predictions with the checked averages.

| Likelihood | Error everywhere (cm) | Error within 300 km of a bad reading (cm) |
| --- | --- | --- |
| Gaussian | 2.92 | 3.86 |
| Student-t | **2.36** | **2.61** |
| 12 nearest readings | 4.93 | 9.48 |

```{figure} ../images/reports/spectral/raw_student.webp
:label: fig-gp-spectral-raw-student
:alt: Sea level from unchecked readings with a Gaussian and a Student-t likelihood, and their difference

Bad readings (ringed) pull the Gaussian map down by up to 14 cm. The Student-t map from the same unchecked readings looks like the checked one in Figure 1.
```

The fitted Student-t has 3.2 degrees of freedom and a scale of 5.0 cm, while the Gaussian needs 15.3 cm of noise. Laplace converged in every fold here, unlike on the Spanish stations. Two choices in the script may explain that: it steps with weights that are always positive, and it uses the expected curvature (Gauss–Newton) in the evidence. Many readings per function help too.

## What is left to do

1. Put the sea level target on the page in place of the CO₂ series, which is a time series and fits the state-space page better.
2. Replace the 60-point toy with rain (Bernoulli) and unchecked sea level (Student-t). Then add storm births (Poisson) and the hottest sea (GEV).
3. Average over kernels with NUTS or VI on the same evidence. Nothing here has done that. The storm births are the best place to look, because only 1,136 events fix the kernel.
4. Try variational Fourier features on the rain target, which has many rows and no exact posterior.
5. Pin the three records in geobench before any result is cited from it. `raw.sha256` holds the checksums. The storm table is updated at its source, so its checksum will change.

## Saved fits: read them, do not refit

Every fit is saved in `reports/gp-spectral-toys/`: the box, the kernel, the likelihood settings, the weights and the held-out predictions. `saved_fits.py` predicts anywhere with numpy, and scipy for the variance:

```python
from saved_fits import load, predict_latent

fit = load("fits/sla_gaussian.all.0.npz")  # one fit to every row
# inputs (P, 2): x_1000km, y_1000km, as in the table
mean, variance = predict_latent(fit, inputs)  # of the latent function
```

To print any row of the results again, run `python fit_targets.py births_poisson`. It reads what is saved and fits only what is missing. `draw_maps.py` redraws every map. `README.md` lists each file, each stored value, the package versions and the install command.
