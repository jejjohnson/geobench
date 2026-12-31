---
title: "Tiny real datasets, and what to test on them"
short_title: "Toy datasets"
label: "toy-candidates"
date: "2026-12-22"
---

11 real datasets under 50 MB, and 25 [toy tests](#design-toy-tests) that share them.
We load a dataset once and run all of its tests.
The choices, rivals, scores and splits are proposals until a test has run.

## The map: shape of the data against number of variables

| Shape | One variable | Several variables |
| --- | --- | --- |
| **Time series**: one place, many days | Florida Current transport; Madrid Retiro station (tests 1, 2, 3, 5) | Climate indices and global temperature; Madrid Retiro station (tests 4, 11, 12) |
| **Spatial field**: one moment, many places | Spanish station network (tests 8, 9) | Spanish station network (test 10) |
| **Space and time**: a map for every day | Small SST box (tests 13, 14); sections across the Gulf Stream (tests 23, 24) | Small SSH and SST box, with drifters (tests 15, 16, 17) |
| **Profile**: one column, many depths | One Argo float, 4901707 (test 18) | One Argo float, 4901707 (test 19) |
| **Events**: when, how many, how big | Madrid Retiro station (tests 6, 7) | Permian methane sources (tests 20, 21), and the looks at them (test 22); the Kikuletwa in flood (test 25) |

## The datasets

| Dataset | What it holds | Size | Access | Look out for |
| --- | --- | --- | --- | --- |
| [Florida Current transport](https://www.aoml.noaa.gov/phod/floridacurrent/data_access.php) | Water carried north past Florida each day, in millions of m³/s, from a seabed cable | 0.6 MB for all 40 yearly files | NOAA, no account. Free, acknowledge NOAA | 1999 has no data. From 2008 a flag marks days filled in by pressure gauges instead of the cable: keep them out of the score. |
| [Madrid Retiro station](https://registry.opendata.aws/noaa-ghcn/) | Daily highest and lowest temperature and rain, 1920 to now | 0.5 MB | GHCN-Daily on AWS, no account | 38,778 good daily highs and 102 nearly full years. Drop values that carry a quality flag. |
| [Spanish station network](https://registry.opendata.aws/noaa-ghcn/) | The same variables at 206 stations | 35 MB for 149 stations, 2010 to 2019 | GHCN-Daily on AWS, no account | 148 stations on the mainland, the Balearics and the north African coast are at least 90% full for 2010–2019, not the 300 we first guessed. AEMET has more, but needs a key. Three traps: 77 of them crowd into the north-east, around Catalonia; six on the south-east coast (Valencia, Alicante, Castellón, San Javier) have the wrong sign on their longitude, which puts them in the sea; and some dates have day and month swapped (69 stations in January to June 2019, one in 2016), which the reader puts right. |
| [Climate indices and global temperature](https://psl.noaa.gov/data/climateindices/list/) | Niño 3.4, NAO, AO, PDO and the global mean temperature, monthly | 0.25 MB | Text at NOAA PSL and NCEI, no account | All start by 1950, and the PDO stops in August 2025. NOAA writes these files again each month, and the global mean changes in every year when it does: the bench keeps 1950 to 2024, and takes the global mean from a file that is final. |
| [Small SST box](https://registry.opendata.aws/noaa-cdr-oceanic/) | Daily sea surface temperature in the Gulf Stream, 33–43°N, 55–65°W, 40 × 40 cells | 23 MB: eight years, and two of cloud masks | NOAA OISST and NASA MODIS, cut out by NOAA CoastWatch, no account | Already a gap-free map made by interpolation. It is a stand-in for the real ocean, and smoother than it. |
| [Small SSH and SST box, with drifters](https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisSSH1day.html) | The same box with sea surface height added, and 71 drifting buoys that crossed it, 2018 and 2019 | 11 MB; the buoys are 1 MB, cut out of 50 MB of chunks | NOAA CoastWatch, and NOAA's Global Drifter Program on AWS, no account | The height map is interpolated too, is marked experimental, and is a departure from a mean: the mean current has to come from elsewhere. Two buoys of three have lost their drogue. |
| [Sections across the Gulf Stream](https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisSSH1day.html) | Sea surface height every tenth day along four longitudes, 55–65°W, March 2017 to December 2025 | 0.4 MB | NOAA CoastWatch, no account | The same interpolated, experimental product. The archive lacks some days, so 21 of the 319 steps are 11 to 14 days long. |
| [One Argo float, 4901707](https://registry.opendata.aws/argo-gdac-marinedata/) | Temperature and salinity from the surface to 2,000 m, in the same box | 6.9 MB | Argo on AWS, no account | 146 profiles of about 1,000 levels: 131 have a full temperature, and 83 of those a good salinity, whose sensor drifted later. The readings are averages over 2 dbar. |
| [Permian methane sources](https://zenodo.org/records/5610307) | 3,067 plumes from 1,756 sources, seen from aircraft on 31 days in autumn 2019; the 2020–21 flights as the test set | 0.5 MB and 0.7 MB | Two tables on Zenodo, CC BY 4.0 | Each row has a source name, place, date, rate and error. The source names look to rest on a distance of 150 m, so they are no independent truth. Flights that saw nothing are not in it. The authors ask you to contact them and consider coauthorship if you use it in research. |
| [Looks at Permian sources](https://doi.org/10.5281/zenodo.17862304) | 532 sources, 497 of them with a plume the authors kept, and every look an aircraft took at them from 30 April to 17 May 2024, with or without a plume | 3.8 MB | Two tables and one JSON file on Zenodo, CC BY 4.0; the pickled files beside them are left out | Only sources seen at least once are listed. The file holds each source twice, with its plumes grouped within 250 m and within 500 m. Some plumes are marked hidden by the authors. |
| [Two rivers in Tanzania](https://doi.org/10.5281/zenodo.7890758) | The level of the Kikuletwa and the Kikavu, about once an hour, April 2022 to April 2023 | 85 KB | One archive on Zenodo, no account; "other (open)" there, GPL v3 inside it | Silences of up to three weeks. The sensor of the Kikuletwa sees no lower than 1.3 m, and gives that value two times out of three. The Kikavu's jumps of two metres and more are false echoes that last a few readings. All rises of the Kikuletwa but one fall in one rainy season. |

## The tests

The claim is shortened from the entry of the knowledge base that is named beside it. "Leads to" names the steps of the [Spain](#toy-spain), [methane](#toy-methane) and [ocean](#toy-ocean) walkthroughs that build on it. A test marked "run" has its numbers on [the results page](../kb/results.md).

### Florida Current transport

| Test | Claim | What is done | Rival | Score | Held out | Leads to | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. Fill the hidden days** (`kalman_smoother`) | The interval is only as good as the covariance fitted to the readings. Across a short gap the estimate is close to a straight line. | Hide days, fill them with a Kalman filter, then check it against a Gaussian process with the matching kernel. The two should agree. | a straight line across the gap | error on the hidden days | the hidden days | Spain 5 and 19 | run |
| **2. Forecast ten days** (`exponential_smoothing`) | It lags any trend by the length of its memory. | Predict the transport 1 to 10 days ahead. | tomorrow equals today | skill over the baseline | four periods in turn, 2001 to 2022, each from the years before it | Ocean 1 and 6 | run |

### Madrid Retiro station

| Test | Claim | What is done | Rival | Score | Held out | Leads to | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **3. Promise 90%, deliver 90%?** (`split_conformal_interval`) | The promise holds on average over all days, not for each kind of day, and only if new days resemble old ones. | Put a 90% interval around a simple forecast of tomorrow's high. | a bell curve fitted to past errors | share of days inside, by season | four periods in turn: 1986–95, 1996–2005, 2006–15, 2016–24 | Methane 9 | run |
| **4. Rain tomorrow, yes or no** (`logistic_regression`, `binned_detection_fraction`) | The S shape is assumed, and the fit is poor at the two ends, where few cases sit. | Predict rain from today's gap between high and low temperature. | how often it rains in that month | Brier score | four periods in turn: 1986–95, 1996–2005, 2006–15, 2016–24 | Ocean 18 | run |
| **5. Does a small network beat a line?** (`multilayer_perceptron_regression`) | An input unlike the training data gets an answer with no warning. | Predict tomorrow's high from the last seven days. | linear regression on the same seven days | squared error, over four random starts | four periods in turn: 1986–95, 1996–2005, 2006–15, 2016–24 | every learned method | run |
| **6. The hottest day of the year** (`maximum_likelihood`) | L-moments has no place for a covariate: every year is a draw from one distribution. | Fit yearly maxima, letting the distribution shift with global temperature (yearly means from the Indicators of Global Climate Change). | one fixed distribution, fitted with L-moments | CRPS, in °C | four periods in turn: 1986–95, 1996–2005, 2006–15, 2016–24 | Spain 10 and 11 | run |
| **7. Count the hot spells** (`runs_declustering`, `gpd_poisson_return_period`) | A longer gap between spells leaves fewer, more independent peaks. A threshold set too low breaks the method, too high starves it. | Group hot days into spells, then predict how often a year reaches a level. | treat every hot day as its own event | Brier score of reaching three levels | four periods in turn: 1986–95, 1996–2005, 2006–15, 2016–24 | Spain 15 | run |

### Spanish station network

| Test | Claim | What is done | Rival | Score | Held out | Leads to | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **8. Map the mean daytime high** (`empirical_variogram`, `optimal_interpolation`) | Distance weighting can never show a peak that no station hit. | Remove the effect of height, then interpolate what is left. This is kriging, under its geoknowledge name. | distance weighting | RMSE | whole blocks of stations | Spain 6 | run |
| **9. Which test split lies?** (`blocked_cross_validation`) | Where gaps come in large shapes, a random split gives an error that is far too small. | Let each split estimate the error of test 8's map, then look at a region neither one has seen. | the random split | claimed error minus true error | one whole region | every map on every path | run |
| **10. Map rain with help from temperature** (`gaussian_process_regression`) | The kernel decides how smooth the answer may be, and the inputs are taken as exact. | Predict yearly rain from position, height and mean temperature at the 144 stations that have both. | linear regression on the same inputs | CRPS | whole blocks of stations | Spain 7 | run |

### Climate indices and global temperature

| Test | Claim | What is done | Rival | Score | Held out | Leads to | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **11. Forecast the indices together** (`linear_inverse_model`) | The future is linear in a few patterns, and the rest is noise. | Fit one linear equation that carries all the indices three months ahead. This is the linear ODE of the first list. | each index stays where it is | skill over the baseline | four periods in turn: 1965–79, 1980–94, 1995–2009, 2010–24 | Spain 3 | run |
| **12. What moves global temperature?** (`ordinary_least_squares`) | Every observation is trusted equally, so one outlier pulls the fit. | Explain the monthly global mean with a trend and a lagged Niño 3.4, with and without the years after the 1991 Pinatubo eruption. | the trend alone | RMSE | five periods in turn, 1970 to 2024 | Spain 4 and 14 | run |

### Small SST box

| Test | Claim | What is done | Rival | Score | Held out | Leads to | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **13. See under a cloud** (`eof_reconstruction`) | A few patterns hold most of the variation, so small features are smoothed away. | Hide the maps under the clouds a satellite met on the same days, and refill them. | a straight line in time at each cell | RMSE inside the holes | the holes | Ocean 7 and 10 | run |
| **14. Forecast the map ten days** (`linear_inverse_model`) | The future is linear in a few patterns, so a feature they do not hold, such as a new eddy, is not forecast. | Compress the maps to a few patterns, give each one a rhythm, and run them forward. | today's departure from the season, kept or fading | skill over the baseline | four years, each from the four before it | Ocean 22 | run |

### Small SSH and SST box, with drifters

| Test | Claim | What is done | Rival | Score | Held out | Leads to | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **15. Turn height into currents** (`f_plane_geostrophy`) | It leaves out the wind-driven flow and anything faster than a few days. | Compute the current from the slope of the sea surface and compare it with drifting buoys. | the mean current of the place | squared error of both components, over a day | the drifters, in eight seasons | Ocean 19 | run |
| **16. Let currents carry the temperature** (`semi_lagrangian_advection`) | Each interpolation smooths, so many small steps blur more than a few large ones. | Move the temperature map with the currents of the day for three days. | the map stays as it is | squared error | every day of 2018 and 2019, in eight seasons | Ocean 21 | run |
| **17. Does temperature help fill height?** (`eof_reconstruction`) | The number of patterns is only as good as the values held out to choose it. | Fill holes in the height maps, once alone and once stacked with temperature. | the same method, height alone | squared error inside the holes | the holes, in eight seasons | Ocean 11 | run |

### Sections across the Gulf Stream

| Test | Claim | What is done | Rival | Score | Held out | Leads to | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **23. Learn how unpredictable each box is** (`noise_from_misfits`) | The noise under which past forecast errors were most probable stands in for whatever the model gets wrong. | Visit 3 of 20 boxes every ten days, and learn the noise of each box from the filter's own forecast errors. | one size of noise for every box | squared error of the whole map | five years in turn, 2021 to 2025, each from the years before it | a filter that improves with experience | run |
| **24. Choose where to look next** (`visits_that_shrink_the_error`) | The error map is all it goes by, so with equal noise the choices are close to ties. | Send the three visits where they shrink the filter's error the most. | the same filter on a fixed round | squared error of the whole map | the same five years | a filter that improves with experience | run |

### One Argo float, 4901707

| Test | Claim | What is done | Rival | Score | Held out | Leads to | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **18. Refill the missing depths** (`cubic_spline_interpolation`) | It overshoots near a jump. | Keep one reading in twenty and rebuild the rest of each temperature profile. | a straight line between readings | RMSE, inside and outside the thermocline | the readings left out | Ocean 14 | run |
| **19. Salinity from temperature** (`gaussian_process_regression`) | Exact training grows with the cube of the number of samples. | Predict salinity from temperature and depth, on a few hundred readings and then on more. | a polynomial in temperature and depth | RMSE | each third of the profiles in turn | Ocean 14 | run |

### Permian methane sources

| Test | Claim | What is done | Rival | Score | Held out | Leads to | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **20. How big are the leaks?** (`maximum_likelihood`) | For a heavy-tailed family the best fit may not exist. | Fit the sizes of the 2019 sources with a heavy-tailed distribution. | a lognormal | log score | three campaigns of 2020 and 2021 | Methane 18 | run |
| **21. Which plumes are the same leak?** (`density_clustering`) | One radius serves the whole set, so groups of different density cannot both be found. | Group the 3,067 plumes by position alone, then compare with the authors' own source names. | round each position to a fixed grid cell | adjusted Rand index against the source names | four parts of the basin in turn, the radius tuned on the others | Methane 11 | run |

### Looks at Permian sources

| Test | Claim | What is done | Rival | Score | Held out | Leads to | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **22. Will the leak still be on?** (`two_state_markov_chain`) | One pair of rates for every source hides that sources differ. | Give the look after a sighting its chance of another, from the hours in between. | one chance at any wait | squared error of the chance | four parts of the basin in turn | Methane 17 | run |

### Two rivers in Tanzania

| Test | Claim | What is done | Rival | Score | Held out | Leads to | State |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **25. When does the river begin to rise?** (`cusum_change_point`) | A sum of small departures from the usual level gives the alarm sooner than a fixed level does. | Raise an alarm as each hourly reading comes in, on thirteen rises told afterwards from their crests. | an alarm at one fixed level | hours lost for each rise, false alarms counted | four stretches of the year in turn | none yet | run |

## What these cannot test yet

- **Methods the knowledge base has no entry for** (autoregressive models, geographically weighted regression, kriging of two variables together): there is no claim to test until someone writes the entry.
- **"Seen k times in n looks"** (`persistence_weighted_mean`): it needs the flights that saw nothing. The table of 2019 lists plumes only; the looks of 2024 have those flights, but no truth for how often a source is on.
- **Methods that real data would not help** (sorting, hashing, joins, caching, changes of coordinates, numerical schemes): their right answer can be computed, so a unit test is faster and stricter.
