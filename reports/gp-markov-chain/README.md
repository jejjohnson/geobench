# A Markov chain: every reading is an addition

The data, fits and figures of tutorial 4.1 of the GP series in pyrox (`docs/gp/gp_chain.md`): the daily temperature at a PIRATA buoy in the tropical Atlantic (15° N, 38° W), which was silent for 172 days in 2012 and 2013, and the clear nights of a satellite over it. The anomaly is a Markov chain, so its precision has three diagonals and each reading adds one number to it.

| Settings | Two years of the page | All 26 years |
|---|--:|--:|
| Size of the anomaly | 0.32 °C | 0.53 °C |
| Memory | 25 days | 95 days |
| Noise of the satellite | 0.42 °C | 0.61 °C |

| Typical error on hidden days | 10 days | 30 | 90 | 180 |
|---|--:|--:|--:|--:|
| A straight line across the gap | 0.12 °C | 0.20 °C | 0.28 °C | 0.35 °C |
| The chain, buoy alone | 0.12 °C | 0.20 °C | 0.28 °C | 0.35 °C |
| The chain, satellite alone | 0.34 °C | 0.34 °C | 0.36 °C | 0.35 °C |
| The chain, both | 0.12 °C | 0.19 °C | 0.28 °C | 0.29 °C |

With the buoy alone the best guess is a straight line, plus an honest error bar. The satellite only helps when the silence is about half a year long, since its errors are shared between nights (a correlation of 0.43 from one night to the next). The settings of the two years give a memory that is too short: with them the chain loses to the straight line (0.34 °C at 90 days).

| File | What it is |
|---|---|
| `data/buoy.csv` | Daily means at 1 m, 1998 to 2023, °C |
| `data/satellite.csv` | AVHRR Pathfinder 5.3, the night pixel over the buoy, °C, with its quality from 0 to 5 |
| `fits/settings.csv` | The best settings for the two years (both instruments, and each alone), for the whole record and for its two halves, with two error bars |
| `fits/memory.csv` | The best score for each memory, for the two years and for the whole record |
| `fits/shared.csv` | The correlation of satellite minus buoy, against the days between two nights |
| `fits/years.csv` | The two years: season, anomalies, and the best guess and its error bar with the buoy, the satellite and both |
| `fits/hidden.csv`, `scores.csv` | Every hidden stretch of 5 to 180 days, and the summary by length and method |
| `fits/timing.csv` | Seconds for one score, with three diagonals and dense, on the machine that ran it |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/chain.mjs` | Every figure in one module: what the tutorial's page loads |
| `chain.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/) and [`gp-many-functions/`](../gp-many-functions/) |
| `model.py` | The readings, the season, the sweeps, the score and its slopes |
| `fetch_data.py` | How `data/` was made: NOAA CoastWatch, without an account |

```bash
pixi run data-pull --recursive reports/gp-markov-chain
pixi run dvc repro reports/gp-markov-chain/dvc.yaml      # the fits (half a minute) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-markov-chain/html/chain.mjs ../pyrox/docs/gp/figures/
```
