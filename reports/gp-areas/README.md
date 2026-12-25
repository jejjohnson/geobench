# Areas

The data, fits and figures of tutorial 4.2 of the GP tutorials in pyrox (`docs/gp/gp_areas.md`): on which share of the days of 2016 was each of 98 named seas warmer than its 90 % threshold? Drifting buoys count the days, 47 of the seas had no buoy, and the prior knows which seas touch. The satellite saw every sea on every day; it is hidden from every model and scores them.

Error of the share in points, where the every-tenth-day rows are the average over the ten days on which such a record can start:

| Model | No buoy | 1 to 30 days | More than 30 days | φ |
|---|--:|--:|--:|--:|
| Every day: divide | no answer | 45 | 20 | |
| Every day: BYM2 | 22 | 30 | 19 | 0.17 |
| Every tenth day: divide | no answer | 48 | 22 | |
| Every tenth day: no map (φ = 0) | 20 | 17 | 15 | 0 |
| Every tenth day: only the map (φ = 1) | 20 | 19 | 14 | 1 |
| Every tenth day: BYM2 | 20 | 18 | 15 | 0.29 |

Dividing says nothing about a sea that has no day left: with every tenth day, it answers for 11 of the 16 seas with 1 to 30 days, on average. On those seas BYM2 is off by 17 points.

Hot days come in a row, so with every day the 95 % range of BYM2 holds the satellite in only 19 of the 51 seas with a buoy, and with every tenth day in 73 % of them. The rest is mostly a shift that no prior can see: the counts are 11 points too warm for the seas with more than 30 days, from the thermometer, the place and the days together.

The map of neighbours hardly helped. A world whose days really are coin flips says why (error at the seas without a buoy, 40 worlds): with the buoys where they were, the map gains nothing (15.4 points without it, 15.5 with). With 37 days for each of 47 seas picked at random, the ICAR is off by 12.2 points and no map by 13.3.

| File | What it is |
|---|---|
| `data/seas.json` | Outlines of the seas (Natural Earth, simplified for drawing), which of them touch, and the parts of the map. The first 98 seas have a neighbour, the others have none and are left out |
| `data/buoys.csv.gz` | Noon readings of drifting buoys in 2016 (NOAA's hourly drifter data, without the warming of the day), with the threshold and the satellite at the same place |
| `data/satellite.csv.gz` | The share of each sea above its threshold on each day, from NOAA's OISST |
| `fits/seas.csv` | Counts, satellite and the guesses of every model for each sea, with every day and with every tenth |
| `fits/scores.csv`, `settings.csv` | Scores and settings of every model on every record |
| `fits/sources.csv` | The gap between a count and the satellite, split into the thermometer, the place and the days |
| `fits/twin.csv` | Forty worlds whose days are coin flips, with the buoys in three arrangements |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/areas.mjs` | Every figure in one module: what the tutorial's page loads |
| `areas.js` | The drawing code, without the numbers. The small tools and the styles are the introduction's, in [`gp-four-forms/`](../gp-four-forms/), the colours of a map are from [`gp-many-functions/`](../gp-many-functions/) |
| `model.py` | The counts, the priors, and the solve: Laplace approximations averaged over a grid of settings |
| `compare.py` | The same model in pyrox-lgm, as a check: the shares differ by at most 2.3 points |
| `fetch_seas.py` | How `data/` was made: NOAA's and Natural Earth's public buckets, without an account |

```bash
pixi run data-pull --recursive reports/gp-areas
pixi run dvc repro reports/gp-areas/dvc.yaml      # the fits (about 6 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-areas/html/areas.mjs ../pyrox/docs/gp/figures/
```
