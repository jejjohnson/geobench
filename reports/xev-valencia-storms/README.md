# How many storms are 319 days of rain?

The fits and figures of tutorial 3.2 of the extremes series in pyrox (`docs/xtreme/xev_declustering.md`): declustering. The days above a line come in groups. We turn them into events in two ways, by runs (an event is over after r quiet days) and by separation (two peaks are at least d days apart), for València's rain, which forgets fast, and for its hot nights, which don't.

The rain is NOAA's (GHCN-Daily, SP000008416), from the report of tutorial 1.2, and `fetch_data.py` gets the nights of the same station. 330 days of rain and 76 nights are missing, and count as quiet. The first figure is GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`), with two more views.

| Days between two events | Rain, runs | Rain, separation | Nights, runs | Nights, separation |
|---|--:|--:|--:|--:|
| every day alone | 319 | 319 | 312 | 312 |
| 1 | 283 | 284 | 174 | 197 |
| 2 | 270 | 284 | 144 | 197 |
| 3 | 264 | 271 | 124 | 173 |
| 10 | 237 | 245 | 69 | 98 |
| 30 | 195 | 203 | 40 | 55 |

On 408 simulated records of 88 summers for each memory, the share whose 90 % range holds the 100-year night:

| Correlation of a night with the next | Every night | Runs, r = 1 | Runs, r = 30 | Separation, d = 3 |
|---|--:|--:|--:|--:|
| 0 | 89 % | 88 % | 76 % | 88 % |
| 0.7 | 84 % | 90 % | 83 % | 90 % |
| 0.9 | 61 % | 90 % | 85 % | 82 % |

What came out:

- **For the rain it hardly matters.** The storm of 100 years is 279 mm (214 to 399) from every day and 294 mm (220 to 433) from 270 storms.
- **With a long memory, days make the range half as wide as it should be.** The best guess hardly changes.
- **Too much declustering is wrong too**: 76 % when nights forget and an event still needs 30 quiet nights to end.
- **Separation cuts a long event into pieces.** The 24 hot nights from 11 July to 3 August 2023 are one event by runs and seven with d = 3.
- **A missing day can delete a storm.** `decluster_separation` drops a peak next to a `NaN`: here five of them, with the 178.2 mm of 11 October 2007.
- **By the total, October 1971 is the largest storm** (311.7 mm), and by the wettest day November 1956 (262.6 mm).

| File | What it does |
|---|---|
| `fetch_data.py` | The nights, from NOAA. By hand: `data/` is kept by DVC |
| `storms.py` | The two records, the line, and the 100-year level of a list of events |
| `fit.py` | Everything the page says about the records. Twenty seconds |
| `made.py`, `judge.py` | Summers whose laws are known, and every way to count on records drawn from them. A minute on four cores |
| `check.py` | The events against a count by hand, and NUTS against the grid. By hand |
| `draw.py`, `storms.js` | The five figures |

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-valencia-storms/html/declustering.mjs ../pyrox/docs/xtreme/figures/
```

Source: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ.
