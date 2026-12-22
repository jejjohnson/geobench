---
title: "Walkthrough: extremes over Spain, from one station to a dynamical model"
short_title: "Spain extremes walkthrough"
label: "toy-spain"
date: "2026-12-22"
---

20 problems on real Spanish weather stations that build towards the last one: how extreme heat, rain and wind change over the country.
Each step adds one idea to the ones before it and runs on the same stations, so when a step fails, the new idea is the one to look at.
Most of the [toy tests](#toy-candidates) that have run use Spanish stations too, from GHCN-Daily, which needs no key.

Stations held out and years held out are the truth wherever they exist. Step 14 asks about a world that did not happen, so nothing can check it directly.
The dataset facts were read on each dataset's own page on 21 December 2026, and no data file was opened for this list, so the columns have to be checked before use. The ratings are proposals, and follow the [complexity scale](#toy-complexity).
None of the steps was run in full on its real data.

## The steps at a glance

| Step | Map | Rating |
| --- | --- | --- |
| 1. Read one AEMET station | D1 C1 | 1 · 1 · 1 · 1 · 1 = 5, starter |
| 2. Clean and homogenise the network | D2 C1 | 3 · 1 · 2 · 2 · 3 = 11, intermediate |
| 3. Forecast the climate indices | D1 C1 | 1 · 2 · 2 · 1 · 2 = 8, starter |
| 4. Regress one station on lagged indices | D1 C1 | 1 · 2 · 1 · 1 · 2 = 7, starter |
| 5. Fill one station's gaps with a temporal GP | D1 C2 | 2 · 1 · 2 · 1 · 1 = 7, starter |
| 6. Universal kriging with spatial block CV | D1 C1 | 2 · 2 · 1 · 1 · 2 = 8, starter |
| 7. Interpolate Spanish stations with a GP | D1 C2 | 2 · 2 · 2 · 1 · 2 = 9, intermediate |
| 8. Use ERA5-Land as a covariate | D2 C3 | 3 · 2 · 2 · 2 · 2 = 11, intermediate |
| 9. Attribute station trends with GWR | D2 C2 | 2 · 2 · 3 · 2 · 2 = 11, intermediate |
| 10. Fit a stationary GEV per station | D1 C1 | 1 · 1 · 2 · 1 · 2 = 7, starter |
| 11. Let the GEV move with GMST | D1 C2 | 1 · 2 · 2 · 1 · 2 = 8, starter |
| 12. GWR for extremes | D2 C3 | 2 · 2 · 3 · 2 · 3 = 12, advanced |
| 13. Model spatial dependence of extremes | D2 C3 | 2 · 2 · 3 · 2 · 3 = 12, advanced |
| 14. Attribute one named event | D1 C2 | 1 · 2 · 2 · 1 · 4 = 10, intermediate |
| 15. Peaks over threshold as a point process | D2 C3 | 2 · 1 · 3 · 1 · 3 = 10, intermediate |
| 16. Forecast next season's exceedance counts | D2 C2 | 2 · 2 · 2 · 1 · 2 = 9, intermediate |
| 17. Spatiotemporal marked point process | D3 C3 | 3 · 2 · 3 · 3 · 3 = 14, advanced |
| 18. Scale the posterior to the whole grid | D3 C3 | 3 · 2 · 3 · 4 · 3 = 15, expert |
| 19. Filter a latent event rate with a Kalman filter | D2 C3 | 2 · 1 · 3 · 1 · 3 = 10, intermediate |
| 20. Dynamical point process with an EnKF | D4 C4 | 4 · 4 · 4 · 4 · 3 = 19, expert |

## Part I: data and drivers

One station, a clean network, the indices, and how they reach a station.

### 1. Read one AEMET station

Seasonal cycle and trend of daily Tmax at one station; gaps and quality flags.

- **Method:** Linear / GLM
- **Data:** AEMET OpenData (Spain)
- **Checked against:** Held-out days at the station (RMSE of the seasonal fit)

### 2. Clean and homogenise the network

QC flags, gaps, minimum record length; detect breakpoints against neighbours (SNHT-style) and keep or adjust the series.

- **Why it is here:** Station moves and instrument changes look exactly like trends; every later step inherits them
- **Method:** Linear / GLM
- **Data:** AEMET OpenData (Spain); ECA&D blended station series
- **Checked against:** Neighbour-difference series flat after adjustment; documented metadata breaks recovered

### 3. Forecast the climate indices

AR and linear-ODE fits to Niño 3.4, NAO, AO, PDO and GMST; estimate the ODE's parameters; forecast a year ahead.

- **Method:** Linear / GLM, state space / KF
- **Data:** Climate indices (NOAA PSL); HadCRUT5
- **Checked against:** Held-out final years of each index (CRPS)

### 4. Regress one station on lagged indices

Monthly anomalies of Tmax and precipitation at one station on GMST, NAO, ENSO, AO with lags; seasonal coefficients.

- **Why it is here:** Joins step 3 to the stations: which index matters, at what lag, in which season, before any space
- **Method:** Linear / GLM
- **Data:** AEMET OpenData (Spain); Climate indices (NOAA PSL); HadCRUT5
- **Checked against:** Held-out years at the station; coefficients stable across folds

### 5. Fill one station's gaps with a temporal GP

Seasonal plus Matérn kernel on daily Tmax; hide real days and score the fill; the same GP as a Kalman smoother.

- **Why it is here:** The first GP is in time, where it is easy to see; the Markov (state-space) form is the bridge to the Kalman filter at the end
- **Method:** GP / kernel, state space / KF
- **Data:** AEMET OpenData (Spain)
- **Checked against:** Real days hidden and refilled (CRPS)

## Part II: space

From a linear baseline to a Gaussian process, then to attribution that varies over the map.

### 6. Universal kriging with spatial block CV

Linear regression on lon, lat, elevation, distance to sea, then kriging of the residual; leave-one-region-out folds.

- **Why it is here:** Sets the baseline the GP must beat, and fixes the held-out design (blocks, not random stations) used by every later step
- **Method:** Linear / GLM
- **Data:** AEMET OpenData (Spain); Copernicus DEM GLO-30
- **Checked against:** Spatial block CV: held-out regions (RMSE, CRPS)

### 7. Interpolate Spanish stations with a GP

Annual mean Tmax at \~300 stations; inputs lon, lat, elevation, distance to sea, slope, aspect; held-out stations score it.

- **Method:** GP / kernel
- **Data:** AEMET OpenData (Spain); Copernicus DEM GLO-30; ESA WorldCover 2021
- **Checked against:** Same blocks as step 6; must beat universal kriging

### 8. Use ERA5-Land as a covariate

GP whose mean is a scaled ERA5-Land field (kriging with external drift); compare with E-OBS at held-out stations.

- **Why it is here:** A gridded product carries the weather the covariates cannot; it is a covariate, never the truth
- **Method:** GP / kernel
- **Data:** AEMET OpenData (Spain); ERA5-Land; E-OBS gridded Europe
- **Checked against:** Held-out stations; must beat steps 6 and 7

### 9. Attribute station trends with GWR

Regress each station on GMST, ENSO, NAO; coefficients vary in space through a GP prior (Bayesian GWR).

- **Method:** Hierarchical Bayes, GP / kernel
- **Data:** AEMET OpenData (Spain); Climate indices (NOAA PSL); HadCRUT5
- **Checked against:** Held-out stations and held-out recent decade (CRPS)

## Part III: extremes

Block maxima: plain, moving with global temperature, pooled in space, dependent in space, and one named event.

### 10. Fit a stationary GEV per station

Yearly, seasonal and monthly maxima; MLE and profile-likelihood intervals; precipitation and wind first, Tmax after (its shape is negative).

- **Why it is here:** Block size, shape-parameter instability and return-level uncertainty are learned on one station before any covariate moves the distribution
- **Method:** Extreme value
- **Data:** AEMET OpenData (Spain)
- **Checked against:** Held-out years: quantile score at the 95–99th percentile

### 11. Let the GEV move with GMST

Block maxima at each station with the location (and maybe scale) a linear function of GMST; return-level change per °C.

- **Method:** Extreme value
- **Data:** AEMET OpenData (Spain)
- **Checked against:** Held-out recent years; likelihood ratio against step 10

### 12. GWR for extremes

Spatial GEV: location, scale, shape with GP priors and covariates; return-level change per °C of GMST.

- **Method:** Extreme value, hierarchical Bayes, GP / kernel
- **Data:** AEMET OpenData (Spain); Climate indices (NOAA PSL); HadCRUT5
- **Checked against:** Held-out stations' return levels (threshold-weighted CRPS)

### 13. Model spatial dependence of extremes

Extremal coefficient by distance, then a max-stable (Brown–Resnick) or r-Pareto model; compare regional return levels with and without it.

- **Why it is here:** Step 12 treats stations as independent given the parameters; neighbouring maxima are not, so regional return levels come out too sure
- **Method:** Extreme value, GP / kernel
- **Data:** AEMET OpenData (Spain)
- **Checked against:** Held-out pairs of stations: joint exceedance frequency

### 14. Attribute one named event

Probability ratio and intensity change of a recorded heat day between today's GMST and a 1.2 °C cooler world, with intervals.

- **Why it is here:** The counterfactual question people actually ask; it reuses step 11 unchanged
- **Method:** Extreme value
- **Data:** AEMET OpenData (Spain); HadCRUT5
- **Checked against:** No world truth (counterfactual): spread across model choices, checked on a cooler past period

## Part IV: events

Peaks over a threshold as a point process, forecast, then in space.

### 15. Peaks over threshold as a point process

Quantile thresholds (or quantile regression), declustering, Poisson–GPD; marks: intensity, duration, volume.

- **Method:** Point process, extreme value
- **Data:** AEMET OpenData (Spain)
- **Checked against:** Held-out years: exceedance counts and mark distribution (Brier, CRPS)

### 16. Forecast next season's exceedance counts

Poisson GLM of summer exceedances on spring SST, ENSO and NAO; Brier and ranked probability scores on held-out years.

- **Why it is here:** The first step scored by waiting: a forecast checked against seasons it never saw, and the first place SST enters
- **Method:** Linear / GLM
- **Data:** AEMET OpenData (Spain); Climate indices (NOAA PSL); OSTIA SST L4 reprocessed
- **Checked against:** Held-out seasons: Brier and ranked probability score

### 17. Spatiotemporal marked point process

Log-Gaussian Cox process of heat or rain events over Iberia; separable vs joint intensity.

- **Method:** Point process, GP / kernel
- **Data:** E-OBS gridded Europe; AEMET OpenData (Spain)
- **Checked against:** Held-out regions and years: counts per cell

## Part V: scale and dynamics

Fast posterior sampling, a filter in one dimension, then the dynamical point process with an ensemble Kalman filter.

### 18. Scale the posterior to the whole grid

Pathwise (Matheron) sampling with Fourier features; emulate the spatial weights with a conditional flow; batched with xarray + dask + JAX.

- **Method:** GP / kernel, flows / generative
- **Data:** E-OBS gridded Europe; ERA5-Land
- **Checked against:** Same score as step 12 at a fraction of the cost; time and memory beside it

### 19. Filter a latent event rate with a Kalman filter

Poisson state-space model for monthly counts at one station; extended or Laplace Kalman filter; compare with a particle filter.

- **Why it is here:** The step 20 EnKF has to update a latent intensity from counts; do it first in one dimension where the answer can be checked
- **Method:** State space / KF
- **Data:** AEMET OpenData (Spain); Climate indices (NOAA PSL)
- **Checked against:** Filtered rate vs a particle-filter reference; held-out months

### 20. Dynamical point process with an EnKF

Latent-ODE intensity, SST as a boundary condition, ensemble Kalman update as events arrive; forecast and hindcast.

- **Method:** EnKF / var DA, neural ODE, point process
- **Data:** E-OBS gridded Europe; OSTIA SST L4 reprocessed; Climate indices (NOAA PSL)
- **Checked against:** Held-out years, scored as forecasts and hindcasts of events (CRPS of counts)

## The order of the variables

- **Temperature first.** It is smooth in space and strongly tied to height, so the Gaussian process steps behave. The shape of its extreme-value distribution is negative (a bounded upper tail), which is why the plain fit in step 10 comes before any covariate.
- **Then rain.** It is mostly zeros, so we model whether it rains, then how much. Its shape is positive and poorly pinned by one station, so pooling (step 12) matters most here, and point processes (steps 15 to 17) fit it best.
- **Then wind.** Exposure and instrument height dominate, so cleaning the network (step 2) is critical. Mean wind and gusts are different variables, and height alone explains little.

## The datasets

| Dataset | What is in it | Resolution and period | Access | Steps |
| --- | --- | --- | --- | --- |
| [AEMET OpenData (Spain)](https://search.r-project.org/CRAN/packages/meteospain/vignettes/aemet.html) | daily Tmean, Tmin, Tmax, precipitation, mean wind, insolation; normals 1981–2010; record extremes. One request returns about 300 automatic stations; a key is needed and AEMET must be cited | station, daily (also hourly, monthly); varies by station | xrtoolz-products AEMET: aemet_daily, aemet_extremes, aemet_normals, aemet_stations (free API key) | 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19 |
| [ECA&D blended station series](https://en.wikipedia.org/wiki/European_Climate_Assessment_and_Dataset) | Tmean, Tmin, Tmax, precipitation, wind, snow depth, sunshine, pressure, humidity, cloud. 3,314 stations in 61 countries as of 2010; the input to E-OBS | station, daily; some series from the 19th century | new loader (KNMI ECA&D download) | 2 |
| [E-OBS gridded Europe](https://cds.climate.copernicus.eu/datasets/insitu-gridded-observations-europe) | Tmean, Tmin, Tmax, precipitation, sea-level pressure, humidity, wind speed, shortwave radiation, elevation. Interpolated from ECA&D stations, so not independent of them | 0.1° daily; 1950–present | xrtoolz-products CDS source, preset to add (insitu-gridded-observations-europe) | 8, 17, 18, 20 |
| [Climate indices (NOAA PSL)](https://psl.noaa.gov/data/climateindices/list/) | Niño 3.4, ONI, MEI, NAO, AO, AAO, PDO, AMO, PNA, SOI, QBO … about 40. The control variables of the Spain progression | monthly; most from 1948 or 1950 | new loader (plain text, a few lines) | 3, 4, 9, 12, 16, 19, 20 |
| [HadCRUT5](https://www.metoffice.gov.uk/hadobs/hadcrut5/) | near-surface temperature anomaly; global mean (GMST). 200 realisations give the uncertainty of GMST itself | 5° monthly; 200 realisations; 1850–present (v5.2.0.0) | new loader (Met Office download) | 3, 4, 9, 12, 14 |
| [OSTIA SST L4 reprocessed](https://data.marine.copernicus.eu/) | foundation SST, sea ice fraction, error. Boundary condition for the Spain progression's last step | 0.05° daily; 1981–present | xrtoolz-products CMEMS: METOFFICE-GLO-SST-L4-REP-OBS-SST (+ NRT) | 16, 20 |
| [ERA5-Land](https://cds.climate.copernicus.eu/) | soil moisture, snow, runoff, T2m, precipitation, evaporation | 0.1° hourly; 1950– | xrtoolz-products CDS: reanalysis-era5-land | 8, 18 |
| [ESA WorldCover 2021](https://developers.google.com/earth-engine/datasets/catalog/ESA_WorldCover_v200) | land cover, 11 classes. Labels or a covariate (land fraction, distance to water) | 10 m; 2020, 2021 | geocatalog STAC (Planetary Computer) / GEE | 7 |
| [Copernicus DEM GLO-30](https://registry.opendata.aws/copernicus-dem/) | surface elevation; slope and aspect derived from it. The topography, slope and aspect covariates | 30 m; single epoch (2011–2015 TanDEM-X data) | geocatalog STAC (Planetary Computer / AWS cop-dem-glo-30) | 6, 7 |
