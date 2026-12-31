# Extremes that happen together

The fits and figures of chapter 14 of the extremes series in pyrox (`docs/xtreme/`): how often two places, or two variables, are extreme at the same time, and which laws say so for rarer days than the record has. Each page has its own scripts to fit, script to draw and drawing code. The days are those of NOAA's GHCN-Daily, cut by `fetch_days.py`. The storms of 14.6 come from [`xev-valencia-peaks`](../xev-valencia-peaks/README.md), and the map from [`xev-moving-heat`](../xev-moving-heat/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 14.1 Tail dependence: χ and χ̄ (`xev_tail_dependence.md`) | `fit_tail_dependence.py`, `draw_tail_dependence.py`, `tail_dependence.js` | `iberia-tail-dependence` |
| 14.2 A Gaussian copula, and where it fails (`xev_gaussian_copula.md`) | `fit_gaussian_copula.py`, `draw_gaussian_copula.py`, `gaussian_copula.js` | `iberia-gaussian-copula` |
| 14.3 Max-stable processes (`xev_max_stable.md`) | `fit_max_stable.py`, `draw_max_stable.py`, `max_stable.js` | `iberia-max-stable` |
| 14.4 Compound events: hot and dry at once (`xev_hot_and_dry.md`) | `fit_hot_and_dry.py`, `draw_hot_and_dry.py`, `hot_and_dry.js` | `iberia-hot-and-dry` |
| 14.5 A normalising flow for joint maxima (`xev_joint_flow.md`) | `fit_joint_flow.py`, `fit_joint_flow_tests.py`, `draw_joint_flow.py`, `joint_flow.js` | `iberia-joint-flow` |
| 14.6 Flows with heavy-tailed bases (`xev_heavy_base.md`) | `fit_heavy_base.py`, `fit_heavy_base_tests.py`, `fit_plain_tail.py`, `draw_heavy_base.py`, `heavy_base.js` | `valencia-heavy-base` |

The stations are those of mainland Spain and the Balearic Islands with at least 45 years' worth of days of both heat and rain between 1950 and 2025: 67 stations. Heat is the maximum temperature of the summer days without the course of the season and the trend, rain the daily sum of the autumn days, unchanged. Every range comes from whole years drawn again, the same ones for all stations.

## What it says

**14.1 Tail dependence**

- **Heat holds on to its neighbours, rain lets go.** At stations 30 to 75 km apart, both are shared in 63 % of the cases at the 1-in-10 level. At 1 day in 100 it is 49 % for heat and 32 % for rain. No curve reaches a floor.
- **Close isn't alike.** Málaga is hot when the wind comes from the land: it shares 2 % of its 1-in-20 hot days with Jerez, 140 km away, and 32 % with San Javier, 350 km away.
- **A season in common looks like tail dependence**: 49 % at 400 to 600 km with all days of the year, 27 % without season and trend.

**14.2 A Gaussian copula**

- **It agrees with the days at 1 in 10, and is asked about rarer ones.** For heat at 1 in 100 it says 47 % where the days say 49 %, for rain 47 % where they say 32 %. A Gumbel copula says 61 % for both.
- **Ten stations or more** above their 1-in-100 rain come on 1 day in 149, and on 1 in 66 with the copula. For heat it is 1 in 59 against 1 in 62.
- **One pair can't tell you.** With 76 summers the right one of two copulas wins in 67 % of made-up records.

**14.3 Max-stable processes**

- **Ordinary years fit, rare ones don't.** At 30 to 75 km, 37 % of the 1-in-10 summers are shared, 55 % in networks made up from the Brown–Resnick process and 46 % in those from a Gaussian copula. For the wettest day it is 18, 31 and 21 %.
- **All of Spain** is worth 13 independent stations for heat and 37 for rain with the process, at every height. With the copula the number grows from 14 to 27 and from 42 to 56 between the 10-year and the 100-year height.

**14.4 Hot and dry at once**

- **Dry summers are hot** at 61 of 66 stations, with a mean correlation of −0.35. Two 1-in-10 extremes meet 2.5 times as often as by chance (2.0 to 3.2), and a Gaussian copula says 2.5, too.
- **Madrid, 2022** is a summer of once in 120 years (40 to 470), in the climate of 2022.
- **The rain decides now.** By the lines of 1965, 98 % of the summers are hot, so hot and dry is as likely as dry, 16 %.

**14.5 A flow for joint maxima**

- **A flow that knows the distance ties with the Gaussian copula** on hidden years: 0.099 nats a year against 0.100 for heat, 0.005 against 0.006 for rain. The Hüsler–Reiss copula, that of a max-stable process, is behind, with 0.073 and 0.004.
- **For one pair 76 years are too few.** The flow is behind the formula at 22 of 24 pairs, and worse than no link at 8.
- **The scores have no edge.** Scores of ranks end where the record ends, and a flow was paid for finding that, at stations 500 km apart, too. So a year's place within its rank is drawn, and only the flow's copula is scored.
- **On made-up records** a flow overtakes a wrong formula with one number between 600 and 1,000 years, and never the right one.

**14.6 Heavy-tailed bases**

- **Beyond the data a flow is its base.** Four flows fitted to 20,000 values stay within a fifth of the truth down to 1 in 100, and say between 50 and 1,500 at 1 in a billion, where the truth is 1,200.
- **On the storms of València** a flow on a generalised Pareto base is as good on hidden storms as the plain law, and says 335 mm in 1,000 years where that one says 597. Only 9 of the 270 storms lie beyond its spline, too few to learn a tail from.

| File | What it is |
|---|---|
| `fetch_days.py` | Fetches the stations from NOAA and cuts them to the years of the chapter, into `data/` |
| `together.py` | The days, the ranks, the counts of joint days, the Gaussian and the Gumbel copula, and years drawn again |
| `storms.py` | Made-up years of a Brown–Resnick process, exact, by the extremal functions of Dombry, Engelke and Oesting (2016) |
| `flows.py` | A coupling flow for two values, and how it is trained |
| `boards.py`, `together.js` | What the figures of the pages share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day reports/xev-valencia-wettest-day reports/xev-iberia-space-maxima reports/xev-iberia-together
pixi run dvc repro reports/xev-iberia-together/dvc.yaml
cp reports/xev-iberia-together/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Source of the records: NOAA, GHCN-Daily, and AEMET for València.
