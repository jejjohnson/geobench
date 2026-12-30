# Reports

One folder per report: its scripts and a README that says what each file is and links to the report. The tables, the saved fits and the maps are on Azure, and git holds their DVC pointers (`<name>.dvc`).

| Folder | Report |
|---|---|
| `gp-likelihood-toys/` | GP likelihoods on 149 Spanish stations (moment form) |
| `gp-precision-toys/` | US stations and Gulf Stream temperature (precision form) |
| `gp-spectral-toys/` | Sea level, rain, storm births and the hottest sea (spectral form) |
| `gp-state-space-toys/` | Real series with gaps (state-space form) |
| `gp-fully-bayesian/` | The figures of the four GP tutorial pages, and fits that average over the kernel's settings |
| `gp-four-forms/` | The introduction to the GP tutorials: one ring of sea level in all four forms |
| `gp-three-approximations/` | The opening of Part II of the GP tutorials: one box of sea level, exactly and approximated in three ways |
| `gp-every-unknown/` | The opening of Part III of the GP tutorials: the temperature under the winter ice, with the mean, the settings, the places and the noise unknown |
| `gp-many-functions/` | The opening of Part IV of the GP tutorials: height, current and temperature in the Kuroshio, tied by a shared map, by physics and by a curve |
| `gp-linear-observations/` | Tutorial 3.2 of the GP tutorials: microwave pixels as averages, the edge of the ice as a known value and fronts as slopes, off Labrador |
| `gp-full-grid/` | Tutorial 3.3 of the GP tutorials: ten thermometers at the equator through the El Niño of 1997, solved from two small matrices |
| `gp-trend-season-space/` | Tutorial 3.4 of the GP series: 43 years of temperature in the Mediterranean as a trend, a season and the weather |
| `gp-markov-chain/` | Tutorial 4.1 of the GP series: a buoy in the tropical Atlantic that went silent, and a satellite, fused with a precision of three diagonals |
| `gp-areas/` | Tutorial 4.2 of the GP tutorials: the share of hot days in 98 named seas, half of them without a buoy, from the list of seas that touch |
| `gp-space-time/` | Tutorial 4.3 of the GP series: 60 days of sea level south of Africa, from two sparse precisions and seven satellites |
| `gp-periodic-grid/` | Tutorial 5.1 of the GP series: one gap-free satellite pass from Kamchatka to Antarctica, solved with one division per wave, and a whole summer of them against five other satellites |
| `gp-equatorial-waves/` | Tutorial 5.3 of the GP series: 38 years of clouds around the equator as travelling waves, a slow part and red noise, with one FFT |
| `gp-tide-stream/` | Tutorial 6.1 of the GP series: a Kalman filter listens to 19 deep-ocean recorders, one reading every 15 seconds, and finds the tsunami of 11 March 2011 in the tide |
| `gp-coast-state-space/` | Tutorial 6.3 of the GP series: 20 years of sea level at twelve tide gauges, with waves that travel up the coast through a Kalman filter, and a search for gauges that jumped |
| `gp-two-coasts/` | Tutorial 7.1 of the GP series: the sea on both sides of Baja California as a graph, solved from its neighbours or from its patterns, with stretches of coast hidden on 20 nights |
| `gp-matheron-rule/` | Tutorial 7.2 of the GP series: 1,000 possible sea floors of the Samoan Passage from six ship crossings, how deep their sills are, and the same in 57 other pieces of the ocean |
| `gp-preconditioned-cg/` | Tutorial 8.1 of the GP series: 20 years of CO₂ from ships in the North Atlantic, solved by products because the table has 24.6 GB, and what the 20 years are worth |
| `gp-lost-buoy/` | Tutorial 8.2 of the GP series: a drifting buoy in the Tasman Sea sends its last message, and where it can be up to 20 days later, from samples of the sea level that seven satellites measured |
| `gp-prediction-caches/` | Tutorial 8.3 of the GP series: the salinity that 1,440 Argo floats sent from the deep Pacific, which of their sensors drift, and how good error bars from Lanczos steps and random probes are |
| `gp-grid-holes/` | Tutorial 8.4 of the GP series: the spring bloom of 2021 in the Bay of Biscay with two thirds of the cells under clouds, solved through a mask over the full table of days and places, and clear days hidden under the clouds of other days |
| `gp-ship-lane/` | Tutorial 8.5 of the GP series: a shipping lane in 138,770 noisy pixels of nitrogen dioxide, solved from a few hundred random rows of the covariance at a time, and raced against conjugate gradients |
| `gp-stopping-early/` | Tutorial 8.6 of the GP series: the waves of an Atlantic storm from a solver that stops early, with an error bar that counts the missing steps, against fewer readings solved to the end |
| `gp-ozone-hole/` | Tutorial 9.1 of the GP series: the size of the ozone hole on one day from 4.9 million pixels, with a prior of 433 places or a grid instead of a table of 192 TB, and what the pixels are worth when an orbit shares its error |
| `gp-baltic-mesh/` | Tutorial 9.2 of the GP series: the surface salinity of the Baltic Sea from 67,852 ship casts, on triangles that follow the coast, and whether the coast is worth it in 47 hidden circles |
| `gp-ocean-oxygen/` | Tutorial 9.3 of the GP series: the water with almost no oxygen in the tropical Pacific, from 104,642 bottles that each listen to 30 others, and how much of the kernel is left |
| `gp-made-of-waves/` | Tutorial 9.4 of the GP series: a stormy week of air pressure over the North Pacific from 453 ships and buoys, with a kernel made of random waves or the waves of a box, and whole barometers hidden to see what the missing waves cost |
| `gp-buoy-day/` | Tutorial 9.5 of the GP series: a year of water temperature at a buoy in the Gulf of Mexico, split into the slow sea and the warming of each day by a state of 35 numbers, and half a year with only two looks a day |
| `gp-ice-windows/` | Tutorial 9.6 of the GP series: the height of the Arctic sea ice from one small GP per window of 200 km, how to put 293 windows together, and what one hidden satellite says about it |
| `gp-dust-gaps/` | Tutorial 9.7 of the GP series: the Saharan dust cloud of June 2020 from inducing places and a few neighbours, strips as wide as the gap between two passes hidden and predicted, and the exact kernel on a small patch |
| `gp-island-hum/` | Tutorial 10.6 of the GP series: a year of ground hum on an island, one noisy minute at a time, summarised in a small state every two hours, and the height of the waves while a buoy was silent |
| `gp-hurricane-wake/` | Tutorial 10.2 of the GP series: the cold wake of Hurricane Lee from 59 million satellite pixels, with a bound that is climbed on a random thousand of them at a time, and what the pixels are worth when a square shares its error |
| `gp-river-plume/` | Tutorial 10.1 of the GP series: how noisy one reading of the salinity off the mouth of the Amazon is, from inducing places whose blind spots count as noise (FITC) or as a fine (VFE), in eight weeks of 2024, and against passes that cross |
| `gp-polar-warming/` | Tutorial 10.5 of the GP series: how warm the North Pole got 31 km up when the polar vortex broke in January 2021, from 141,083 profiles summed up by spherical harmonics and waves in time, and by a basis that lives in a cap |
| `gp-glacier-speed/` | Tutorial 10.4 of the GP series: the speed of a Greenland glacier through twelve years from 211,752 readings, summed up by 2,700 weights in one solve, and what whitening repairs |
| `gp-warm-layer/` | Tutorial 10.7 of the GP series: the warm layer under the Arctic sea ice from 27 drifting profilers, as samples made of a draw from the prior and a correction at 2,000 inducing places, and every instrument hidden once |
| `gp-sky-river/` | Tutorial 10.3 of the GP series: the water vapour of the atmospheric river that hit California in December 2010, from summaries of 238,599 satellite readings with a full table or one error bar each, places or averages, and what each forgets |
| `gp-red-tide/` | Tutorial 11.1 of the GP series: 781 water bottles from the red tide off Florida in August 2018, each read as a count, a value with a limit, a category or yes or no, with hidden pieces of coast, odd salinities, casts that keep their sign, and storms in bins |
| `gp-wind-burst/` | Tutorial 11.2 of the GP series: the wind over the central Pacific in October 2026 from 2,232 speeds without a direction and a few buoys, each speed replaced by a plain reading with its own error bar, with rules for averages under a Gaussian, exact samples on small pieces, and ASCAT as the judge |
| `gp-winter-birds/` | Tutorial 11.3 of the GP series: the northern fulmars that a ship counted off New England in January 1984, with Newton's method on 268 surveys, Laplace and posterior linearisation against exact draws, hidden days, and ships' thermometers whose curvature is negative |
| `gp-smoke-day/` | Tutorial 11.4 of the GP series: how far one could see from 352 airports while the smoke of June 2023 lay over New York, when most reports only say "10 miles or more". Expectation propagation and Laplace against the exact answer, their evidence, rounds that never settle, and sites with a negative precision |
| `gp-clear-sky/` | Tutorial 11.5 of the GP series: where in Costa Rica the sky is open when Sentinel-2 comes by, from the clear or cloudy looks of one month, with GOES-16 as the judge. Variational inference against EP, Laplace and the exact answer: natural steps and Adam, error bars, settings by the bound, and a judged map |
| `gp-lightning-days/` | Tutorial 11.6 of the GP series: on how many days lightning comes to the launch pads of Cape Canaveral, from 39 years of yes or no and from maps of single months. Gaussian sites with a sparse precision (INLA) or a Kalman smoother as the regression, against exact answers: steps, evidence, the grid over the settings, skewed marginals, missing days judged by the airfield |
| `gp-ocean-warming/` | Tutorial 12.1 of the GP series: how deep is the layer that the sun warms at Ocean Station Papa, from eleven summers of temperature and heat at the surface. A trend with a flat prior, then physics with a Gaussian process for its misfit, judged by thermometers on the wire: which settings, September, slow against fast changes, and what the wind explains |
| `gp-two-currents/` | Tutorial 12.2 of the GP series: how warm is the sea at 400 m off Argentina, from Argo floats and the sea level. A neural network chooses the inputs of the kernel: the evidence against hidden floats from 50 to 4,647 profiles, a limit on how far distances may change, a Gaussian process on the last layer, early stopping, a known noise and ten networks together |
| `gp-ships-and-drifters/` | Tutorial 13.1 of the GP series: how fast the Mediterranean cools in the wind, from one ship a day or from drifting buoys. The settings of the Gaussian process are sampled with the function integrated out, as a parameter, or made from white noise: the same answer three times, and a price that depends on the thermometer |
| `gp-soil-memory/` | Tutorial 13.2 of the GP series: how long the soil in Oklahoma remembers the rain, at five depths. Priors on the settings of the Gaussian process in three fast forms, a sparse precision, two FFTs and a filter: the same answer, and the cheapest gradient makes the most expensive draw |
| `gp-one-pass/` | Tutorial 13.3 of the GP series: how tall and how wide the eddies of the Mozambique Channel are, from one pass of a satellite. The settings lie on a long ridge, and 65 visits judge the best ones against the average over all of them |
| `gp-ringing-bay/` | Tutorial 13.4 of the GP series: how Monterey Bay swings after three tsunamis. The periods have many best values, and 48 starts for each window show which tops there are, how often they are found, and how much they weigh |
| `gp-new-buoy/` | Tutorial 13.5 of the GP series: a new wave buoy with a week of data borrows its settings from eleven others. Alone, one setting for all, or a group with a centre and a spread, judged in ten weeks of a winter |
| `gp-lost-raft/` | Tutorial 14.1 of the GP series: where a lost raft is after some days, and how warm its water is, on satellite maps of the current and the temperature off Newfoundland. A place with an error bar goes through a GP by its slope, a few places, a closed form or a thousand rafts, judged by drifting buoys |
| `gp-one-number/` | Tutorial 14.2 of the GP series: one hidden number for a whole temperature profile of Argo south of Australia. PCA, point estimates and the Bayesian GP-LVM fill in the deep part of 300 profiles from their top |
| `gp-arctic-year/` | Tutorial 14.3 of the GP series: daily temperatures of Longyearbyen, where winter days scatter four times as much as summer days. One noise, a window and a second GP for the noise, learned from one to five years and judged on twenty others |
| `gp-frozen-mercury/` | Tutorial 14.4 of the GP series: 45 winters in Yakutsk without the days on which a mercury thermometer freezes. Four ways to treat such days, judged on the hidden temperatures and on the warming, and what a gap costs in each form of a GP |
| `gp-green-circles/` | Tutorial 15.1 of the GP series: a year of vegetation index over irrigated fields in Kansas, with a Gaussian process for each of 16,384 pixels. The same loop in four ways, from 94 to 0.12 seconds, and settings that are shared, own, or from a group, judged on hidden passes |
| `gp-storm-surge/` | Tutorial 15.2 of the GP series: the highest water level along the coast of Texas and Louisiana as a function of the hurricane, from a small simulator on fine and coarse cells. Coarse runs against fine ones for the same computing time, how many functions 60 points need, and a gauge that has missed most storms |
| `gp-balloon-winds/` | Tutorial 15.3 of the GP series: winds and heights at 500 hPa from the weather balloons of North America. The wind as a slope, a turned slope or both of a hidden function, the height through the geostrophic balance, and a learned mix that finds no connection |
| `gp-ice-edge/` | Tutorial 16.1 of the GP series: the edge of the sea ice near Svalbard from 200 readings, on ten maps. A deep GP of two layers, each with inducing points or random waves, against one smooth layer and one layer in a given S-curve |
| `gp-next-hour/` | Tutorial 16.2 of the GP series: the sunshine in an hour at four American stations. A deep GP with random draws or sigma points between its layers, trained on the average of the logs or the log of the average, against one layer and the 100 most similar hours |
| `gp-ice-clock/` | Tutorial 17.1 of the GP series: is there a clock of 1,470 years in the ice of Greenland? The evidence and leave-one-out give different answers, tested on made-up cores with a clock in them, and pieces of the core hidden to see which score finds better settings |
| `gp-el-nino/` | Tutorial 17.2 of the GP series: El Niño forecast up to a year ahead, 552 times, and scored with the CRPS, coverage and rank histograms. The error bars look right in total, but are too short in November and too long in April, and paths with shuffled months get the same scores for single months as real ones |
| `gp-sea-floor/` | Tutorial 18.1 of the GP series: the source of the tsunami of 29 July 2025 off Kamchatka, found with few runs of a small ocean simulator and compared with eight recorders. Expected improvement, the lower bound and Thompson sampling against a spread design and a downhill search, and the emulator that each leaves behind |
| `gp-reef-thermometers/` | Tutorial 18.2 of the GP series: where to put a few thermometers around the Great Barrier Reef, chosen from the variance of a GP before anything is measured, and judged on the summers of 2011 to 2026. The largest doubt, mutual information, the whole sea or only the reef, every set of four, and the wrong settings |
| `kern-gulf-stream/` | Tutorial 1.1 of the kernel series: a ship crosses the Gulf Stream, and one curve through its 19 readings is computed as similarities, features, a covariance and a penalty |
| `kern-water-bottles/` | Tutorial 1.2 of the kernel series: 597 water bottles off California and one matrix, averaged to compare two years, solved for nitrate, decomposed into kinds of water, and differentiated |
| `kern-ligurian-sea/` | Tutorial 2.1 of the kernel series: eight base kernels on ten years of temperature at one station off Nice, and the data and the four pictures of chapter 2 |
| `kern-season-weather/` | Tutorial 2.2 of the kernel series: a season plus weather, a season that slowly changes, and weather that is stronger in summer, on the same station |
| `kern-warm-layer/` | Tutorial 2.3 of the kernel series: temperature against time and depth at the same station, one RBF, and five maps in front of it: scales, doublings of the depth, a circle for the year, a tilt |
| `kern-three-patterns/` | Tutorial 2.4 of the kernel series: kernels made of features and weights: waves of a year, sines on a box, Legendre polynomials, and three patterns learned from 42 temperature profiles, which fill in a profile from two readings |
| `kern-buoy-gaps/` | Tutorial 2.5 of the kernel series: kernels made by putting weight on frequencies: the spectrum of the hourly sea surface temperature at a buoy, a long tail with a peak at one day, and 36 hidden hours in 23 summer windows |
| `kern-salt-from-heat/` | Tutorial 2.6 of the kernel series: one kernel for two outputs: the salinity of the deep water off Nice, known on one cruise in six, guessed from the temperature of all cruises |
| `kern-world-map/` | Tutorial 3.1 of the kernel series: is it valid? A bell over distances on the globe is not a kernel, and a world map of the sea temperature from 300 places breaks. The data is for all of chapter 3 |
| `kern-ocean-patterns/` | Tutorial 3.2 of the kernel series: how much a kernel holds: the eigenvalues of three kernels on 3,000 noisy readings of the sea temperature, the number of patterns above the noise, and what can be thrown away |
| `kern-ocean-reach/` | Tutorial 3.3 of the kernel series: how to choose the length of a kernel: rules that look at the places, alignment and leave-one-out, for even and crowded places on the world map of the sea temperature |
| `kern-cold-waves/` | Tutorial 3b.1 of the kernel series: differences and distances: cold waves that travel to the west near the equator, seven buoys, and a kernel that knows the direction |
| `kern-two-oceans/` | Tutorial 3b.2 of the kernel series: which distance? Both sides of Panama from 50 or 100 readings, with straight distances over land, no crossing of land, and the shortest way by sea |
| `kern-hidden-distance/` | Kernel tutorial 3b.3: the distance hidden in twenty years of sea temperature around Panama, a test for distances, and the way by sea repaired |
| `kern-many-points/` | Kernel tutorial 3b.4: memory, rounding and neighbours for 97,679 altimeter readings over the southwest Atlantic |
| `kern-winter-rain/` | Kernel tutorial 4.1: the rain of 76 winters in Florida from 10,988 cells of sea temperature, with a weight per cell and with a weight per winter, and the forecast for 2026/27 |
| `kern-split-window/` | Kernel tutorial 4.2: the sea temperature of drifting buoys from the infrared channels of GOES-16, with new columns or with a kernel, random waves, and a tree that resists |
| `kern-two-dials/` | Kernel tutorial 5.1: kernel ridge over 80 settings of its length and ridge, tested on pixels, days and slants left out, on the pixels of `kern-split-window/` |
| `kern-error-bars/` | Kernel tutorial 5.2: error bars and evidence of a Gaussian process on the pixels of `kern-split-window/`, checked on new days and at an edge that it has never seen |
| `kern-cloud-or-sea/` | Kernel tutorial 5.3: sea, low cloud or high cloud in infrared pixels of GOES-16, judged by drifting buoys, with a line and with a kernel, and a map of the tropical Atlantic |
| `kern-buoy-map/` | Kernel tutorial 5.4: the sea temperature between the drifting buoys of one hour, from an average, a local line and a solve |
| `kern-slow-waves/` | Kernel tutorial 5.5: an attention head as a kernel smoother that learns whom to listen to, on eight weeks of moving sea level in the Pacific |
| `kern-two-sensors/` | Kernel tutorial 5.6: nitrate off California with and without temperature and salinity in one kernel, for four ways to share the stations |
| `kern-moving-layer/` | Kernel tutorial 6.1: temperature profiles on the equator in the Pacific, with PCA and kernel PCA, and a straight or a curved way back |
| `kern-sea-and-rain/` | Kernel tutorial 6.2: sea temperature and rain over the tropical Pacific, with CCA and kernel CCA, for the right and for wrong years |
| `kern-lost-dates/` | Kernel tutorial 6.3: sea level maps of an eddy in the Gulf of Mexico without their dates, put in order with a graph of neighbours |
| `kern-three-oceans/` | Kernel tutorial 7.1: water samples from three seas without labels, sorted by k-means, kernel k-means and a graph of neighbours |
| `kern-lost-salt/` | Kernel tutorial 7.2: Argo salinities that experts later rejected, flagged with a one-class model that has seen only good samples |
| `kern-new-lava/` | Kernel tutorial 7.3: two satellite images of La Palma, before and after the lava of 2021, and seven scores for an unusual change |
| `kern-edge-of-track/` | Kernel tutorials 8.1 to 8.4: a microwave sounder whose channels depend on its viewing angle; measure this link, take it out of a regression and of kernel PCA, and train a network without it |
| `kern-long-equator/` | Kernel tutorial 9.1: the temperature at 100 m under the tropical Pacific from Argo profiles; the lengths of a kernel learned with the gradient of a held-out error |
| `kern-next-tide/` | Kernel tutorial 9.2: the tide at San Francisco, 60 days learned and 60 forecast; the frequencies of a kernel learned from the peaks of the spectrum |
| `kern-reef-depth/` | Kernel tutorials 9.3 and 9.4: the depth of the reef off Key Largo from the colours of a Sentinel-2 image; a network in front of a kernel, and the kernel inside a network |

```bash
pixi run data-pull reports/gp-spectral-toys/fits.dvc   # one folder of one report
pixi run data-pull --recursive reports                 # every report
```

## What a report is made of

| File | What it holds |
|---|---|
| `configs/reports/<report>.yaml` | The settings, a section for each script: sizes, seeds, starting points, places, grids |
| `<script>.py` | Reads its section with `read_settings(__file__)`, then fits, hides or draws |
| `dvc.yaml` | A stage for each step, with the scripts and the package modules it uses as `deps` and the sections as `params` |
| `src/geobench/tutorials/` | What two reports or more need: the pages of the figures, kernels, flat maps, jobs side by side |
| `xev-seville-hottest-day/` | Tutorial 1.1 of the extremes series: the hottest day of each year at Seville airport since 1951, a GEV, and the temperature that comes once in a hundred years, with the ranges tested on made-up records and on the years that came later |
| `xev-valencia-wettest-day/` | Tutorial 1.2 of the extremes series: the wettest day of each year in València since 1938, under a normal law and under a GEV, and how far apart the two are in the tail |
| `xev-seville-block-maxima/` | Tutorial 2.1 of the extremes series: what to keep of 72 years in Seville. Blocks of a week to a year, a law for each season, one to ten days or heatwaves a year, and missing days, with the ranges tested on simulated records |
| `xev-iberia-space-maxima/` | Tutorial 2.2 of the extremes series: maxima in space. 76 years of daily maps of Iberia, blocks of cells and their borders, how many places a block is worth, and windows that slide, with the ranges tested on simulated records |
| `xev-ebro-minima/` | Tutorial 2.3 of the extremes series: minima. The coldest night of 75 winters in Zaragoza and the lowest flow of the Ebro in 78 years, the GEV of the flipped numbers, where to cut the year, and a law that knows a river can't run below zero |
| `xev-three-tails/` | Chapter 4 of the extremes series, a script and a set of figures for each page. 4.1: the GEV and its three types in Seville, one law for blocks of one to four years, and how long a record has to be to know its type. 4.2: a Gumbel, a straight line, for the same record, for each month, and against the GEV on made-up records. 4.3: a heavy tail, the rain of València, averages that don't exist, and what a prior from the world's stations is worth. 4.4: where the ceiling of the heat is, and how little a record knows of it. 4.5: four error bars on a return level, which of them hold the truth, and a level for the life of a building |
| `xev-two-climates/` | Chapter 9 of the extremes series, a script and a set of figures for each page. 9.1: how much more likely the warming made the hottest day of Madrid's record, what a ratio without an upper limit can say, and a test of such a ratio on 25 later years. 9.2: how much hotter, or wetter, a day that is just as rare is, and a drift in the rain of the maps that 40 stations don't have. 9.3: how often a record falls in Seville, against how often it should |
| `xev-iberia-drivers/` | Chapter 7 of the extremes series, a script and a set of figures for each page. 7.1: the hottest day of the year in Iberia with a location that follows the warming of the globe, against the calendar and a law that stands still, on hidden years, on the 25 years after the fit and in 997 cells. 7.2: the wettest five days of the winter and the North Atlantic Oscillation, a design matrix with a second driver, the level of a known and of any winter, and what a forecast is worth. 7.3: the Pacific and the slow Atlantic, a search over seasons and lags against shuffled years, the two halves of the record, and made-up slow series that look good. 7.4: the wettest day of each month in Valencia, with seasons as waves in the location and the scale, dry months censored, and the year as the product of its months. |
| `xev-iberia-drivers/` | Chapter 7 of the extremes series, a script and a set of figures for each page. 7.1: the hottest day of the year in Iberia with a location that follows the warming of the globe, against the calendar and a law that stands still, on hidden years, on the 25 years after the fit and in 997 cells. 7.2: the wettest five days of the winter and the North Atlantic Oscillation, a design matrix with a second driver, the level of a known and of any winter, and what a forecast is worth. 7.3: the Pacific and the slow Atlantic, a search over seasons and lags against shuffled years, the two halves of the record, and made-up slow series that look good. 7.4: the wettest day of each month in Valencia, with seasons as waves in the location and the scale, dry months censored, and the year as the product of its months. 7.5: twenty indices for the winter rain of Seville, LOO and WAIC against winters really left out, and two leaks: picking before scoring, and hiding single values of a map. |
| `xev-seville-fits/` | Chapter 6 of the extremes series, a script and a set of figures for each page. 6.1: maximum likelihood for the hottest days of Seville, four ways to the top, error bars from the curvature, the year that decides the shape, and what 15 to 150 years know of it. 6.2: priors on the shape, what each believes before it sees a year, one learned from the rest of Iberia, and what a wrong one costs. 6.3: four plots that check a fit, a band that knows the law was fitted, six bad fits, and how often four tests find them. 6.4: a fit from weighted sums, and when it beats the likelihood on short records |
| `xev-moving-heat/` | Chapter 8 of the extremes series, a script and a set of figures for each page. 8.1: a line for the location of Seville's hottest days, what a prior on its slope claims, a 100-year level with a date, and how long a record has to be before a slope shows. 8.2: a P-spline in place of the line, whose number of bumps doesn't matter and whose future is a choice. 8.3: a Gaussian process in time, whose lengthscale the record hardly knows, and which goes back to its mean after the last year. 8.4: lines for the scale and the shape too, in every cell of Iberia, and how many cells show a trend by luck. 8.5: what a return level means when the law moves, for a year and for a window of years, and how levels from 1980, 1990 and 2000 did afterwards |
| `xev-drifting-heat/` | Chapter 10 of the extremes series, a script and a set of figures for each page. 10.1: a random walk for the location of Seville's hottest days, what a step size claims, why the walk stays after the last year, and how it does on made-up records that stand still, walk, climb or jump |
| `xev-forced-heat/` | Chapter 11 of the extremes series, a script and a set of figures for each page. 11.1: a small network that says how fast the location of Madrid's hottest days moves, what it may look at, the prior that keeps it calm, what happens without one, and how it does on made-up records that stand still, climb, bend or swing |
| `xev-drifting-heat/` | Chapter 10 of the extremes series, a script and a set of figures for each page. 10.1: a random walk for the location of Seville's hottest days, what a step size claims, why the walk stays after the last year, and how it does on made-up records that stand still, walk, climb or jump. 10.2: every month in place of every year, with a slow state and a fast one that go through a Kalman filter, and a Gaussian in place of each month's GEV. 10.3: the 100-year level as it was known in each year, from a bank of small filters |
| `xev-valencia-thresholds/` | Tutorial 3.1 of the extremes series: thresholds. 88 years of rain in València against one line for all days, a percentile, a line for each season, month or date, and a rolling line: what each keeps, what it leaves out, and what that does to the storm that comes once in 100 years |
| `xev-valencia-storms/` | Tutorial 3.2 of the extremes series: declustering. The days above a line as events, by runs and by separation, for 88 years of rain and of hot nights in València, how long the quiet between two events has to be, and what counting days does to a range, on simulated summers that remember |
| `xev-valencia-clumps/` | Tutorial 3.3 of the extremes series: the extremal index. How much rain and hot nights in València clump, by runs and from the gaps, how much of that is weather, season and climate, and the estimates on simulated records whose index is known |
| `xev-valencia-peaks/` | Chapter 5 of the extremes series, a script and a set of figures for each page. 5.1: the law of the excess of 270 storms in València, what it does when the line goes up, and four other laws on hidden years. 5.2: the mean residual life plot, seven rules that pick the line on climates with a known answer, and a vote of all lines. 5.3: the return level taken apart into a rate and a tail, and one half of the record against the other. 5.4: the Poisson–GEV, which fits storms, yearly maxima and gaps with one set of numbers |
| `xev-iberia-moving-line/` | Tutorial 3.4 of the extremes series: thresholds from a quantile regression. A line for the summer days of Seville that knows the year, the season or the warmth of the peninsula, its rise in all of Iberia, today's 100-year level, and a test on simulated summers whose warming is known |
| `xev-atlantic-landfalls/` | Tutorial 15.1 of the extremes series: the homogeneous Poisson process. 205 hurricanes that reached the United States in 126 seasons, their counts, the gaps between them, and 11.8 years without a major one, with the ranges tested on simulated records |
| `xev-valencia-rain-season/` | Tutorial 15.2 of the extremes series: the inhomogeneous Poisson process. 226 storms at València in 88 years, with a rate that is constant, one a month, or a sum of waves around the year, scored on hidden years; the chance of a storm in a window, and the clock of the season |
| `xev-nao-storm-counts/` | Tutorial 15.3 of the extremes series: a rate with covariates. The lows that pass Iceland, Ireland and Portugal in 296 winter months and the NAO of each month: the effect of one unit at 178 places, the spread that is left, scores on hidden winters, and how many winters it takes |
| `xev-valencia-made-storms/` | Tutorial 15.4 of the extremes series: how to make the events of an inhomogeneous Poisson process. Storms for València from its seasonal rate, by inversion and by thinning, against what the rate expects in each month; a ceiling that is too low, a clock that is too coarse; and the chance of two storms close together |
| `xev-old-faithful-gaps/` | Tutorial 15.5 of the extremes series: renewal processes. 298 gaps between the eruptions of Old Faithful, with six laws scored on hidden days, from the exponential to two groups and to gaps that depend on the last eruption; the wait that is left after some quiet minutes; and how long a record has to be |
| `xev-central-italy/` | Chapter 16 of the extremes series, self-exciting events: a year of quakes in Central Italy, with a folder of figures for each page. 16.1: a Hawkes process against a constant rate and a rate that repeats the last day, scored on ten hidden months; who set off whom; and how long a record has to be. 16.2: an exponential, two of them, a power law and a kernel without a formula, on the same months; the week ahead; and when a record can tell two kernels apart. 16.3: how sure we are of the number of quakes that a quake sets off, with three priors, day after day, for two kernels and four magnitudes |
| `xev-valencia-rain-drivers/` | Tutorial 16.4 of the extremes series: a self-exciting process with a background that moves. The wet days of València from the season, the lows of the ERA5 reanalysis and the wet days before; the scores of each part on hidden years; and the children that a fit finds in records made without any |
| `xev-valencia-hidden-rate/` | Tutorials 17.1 to 17.4 of the extremes series: a Cox process with a Gaussian process in its log-rate. The wet days of València from a season and a rate that nobody sees; its scores on hidden years against a self-exciting process, and whether made records can tell the two apart; and a Kalman filter for the days with rain of each month, with a fast memory and a slow one; and a rate that is off or on, for about a day at a time; and years that share one differential equation, learned from their events |
| `xev-central-italy-history/` | Tutorial 17.5 of the extremes series: the rate of quakes in Central Italy, read from the list of quakes by a recurrent network, a power law and both together; how many quakes a network needs; and what a network that has read made quakes says about the real ones |
| `plot-standards/` | Not a report: the source of the two apps with the 103 standard plots, `docs/apps/plots/` and `docs/apps/plots-static/`, and how to add a plot |
| `two-small-systems/` | An epidemic and a drug from the same code: a flu wave four weeks ahead and a drug in the blood over a day, each against a simple rival. Its plots are in the browser of the docs |
| `new-methods-small-records/` | Four new methods of the knowledge base and of systemax on small public records, each against a simple rival: the carbon and the plankton off Bermuda, four stock markets and the planet's warming. Its plots are in the browser of the docs |

```python
from geobench.tutorials.settings import read_settings

CONFIG = read_settings(__file__)   # the section `fit` of configs/reports/<report>.yaml, for fit.py
LENGTHS = CONFIG["lengths"]        # a list comes back as a tuple
```

A new report starts from the layout of the last one: write its settings file, import from `geobench.tutorials` before writing a helper, and add a helper there, with a test, when a second report needs it. A stage that runs in an environment of its own begins with `env PYTHONPATH=../../src` and lists `pyyaml` in `needs.txt`.

A text (a title, a label), an address and a constant of nature stay in the script. So do the stopping rules of an optimiser. The four `gp-*-toys` reports and `gp-fully-bayesian/` (but its `draw_spectral.py`) are older than this layout and keep their own.

## Figures

Every figure comes in two light versions, drawn from the saved fits:

| | Where | What for |
|---|---|---|
| PNG | `gp-*-toys/maps/`, or `figures/` for the state-space report | Papers, slides, a quick look. 256 colours, 35 to 490 KB |
| HTML | `gp-*-toys/html/` | Point to read values, zoom, switch layers off. One file each, 40 to 580 KB, that needs no network: open it, or put it in an `<iframe>` |

DVC redraws the figures whose fits, script or page changed:

```bash
pixi run data-pull --recursive reports
pixi run dvc repro reports/gp-precision-toys/dvc.yaml   # then: pixi run data-push reports/gp-precision-toys/dvc.yaml
```

To build another figure on one of them, read its panels back as numpy arrays, or write a new one with `write_figure`:

```python
from geobench.figures.interactive import read_figure
figure = read_figure("reports/gp-spectral-toys/html/sla_gaussian.html")
sea_level = figure["panels"][0]["layers"][0]["values"]   # (81, 311), cm, from 20°S to 20°N
```

Values read back are good to 1 part in 4,096 of their range; for more, use the saved fits. `src/geobench/figures/interactive.py` lists the layers a figure can have. It needs only NumPy to read, so another project can install geobench or copy that file and the page beside it.

The Spanish stations behind two of these reports have day and month swapped in some dates (January to June 2019 at 69 stations, and in 2016 at one); `gp-state-space-toys/check_dates.py` shows the fault. The raw record is kept as the archive published it, and geobench's reader puts the dates right (`rows_with_true_dates`). Two examples keep a wrong date on purpose, as a real outlier: the Student-t case of `gp-likelihood-toys/` and the `gap_*` cases of `gp-state-space-toys/`.

After a change to a tracked folder: `pixi run dvc add <folder>`, `pixi run data-push <folder>.dvc`, and commit the `.dvc` file. Ruff skips this directory: the scripts of a finished report keep the style they were written in.
