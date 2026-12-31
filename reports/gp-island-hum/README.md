# The waves while the buoy was silent

The data, fits and figures of tutorial 10.6 of the GP series in pyrox (`docs/gp/gp_inducing_states.md`): a seismometer on Santa Barbara Island, California, hears the ocean waves as a hum of the ground. One noisy reading a minute of the year 2021 (496,100 of them) is summarised in 4,381 states of a Markov GP, one every two hours (pyrox-ssm's `InducingStatesPrior`), and the hum says how high the waves were while NOAA's buoy 46025 was silent for nine days in December.

**How good is the summary?** On 60 days with Gaussian noise a Kalman filter over every minute gives the exact answer (Matérn-3/2, memory 0.57 days, score −71,012.6 nats).

| Inducing times a day | 1 | 2 | 4 | 8 | 12 | 24 |
|---|--:|--:|--:|--:|--:|--:|
| Nats lost, states | 36,933 | 6,603 | 866 | 113 | 32 | 4.0 |
| Nats lost, values at the same times | 69,680 | 15,759 | 2,624 | 339 | 82 | – |
| Memory that the bound picks, days | 5.98 | 2.19 | 1.01 | 0.68 | 0.61 | 0.57 |

Half the spacing brings the nats lost down to an eighth. With too few states the bound prefers a memory that is too long.

**Is it worth it?** With Gaussian noise it is not: the exact filter and smoother takes the same time (`fits/cost.csv`). With the noise that the hum really has (a Gamma, and now and then an earthquake), the states take less time than a filter over every minute in each round. An average over each hour is a simple rival that is nearly as good on this record (`fits/averages.csv`).

**From the hum to the waves.** The year is cut into 39 pieces of 225 hours, each hidden in turn. 38 of them have enough readings to be scored.

| How the hole is filled | Error of log height | Metres | Better than the straight line |
|---|--:|--:|--:|
| The hum | 0.194 | 0.24 | 33 of 38 |
| Median of each hour of the hum, no GP | 0.195 | 0.24 | 33 of 38 |
| Mean of the other pieces | 0.300 | 0.37 | 17 of 38 |
| Straight line across the hole | 0.290 | 0.34 | – |
| The next buoy, 40 km away | 0.138 | 0.16 | 37 of 38 |

The GP is not what limits this test: its error bar is 23 times smaller than the scatter between the ground and the waves (`fits/line.json`).

| File | What it is |
|---|---|
| `data/hum.npz` | Power of the ground's motion between 0.25 and 0.35 Hz, a number a minute of 2021 |
| `data/waves.csv` | Wave height at buoys 46025, 46221, 46222 and 46086, hourly |
| `fits/exact.json` | The exact fit of three Matérn kernels on 60 days |
| `fits/spacing.csv`, `refit.csv` | Nats lost and the error of the map for each spacing, and the settings that the bound picks |
| `fits/averages.csv`, `hidden.csv` | The rival with averages, and half days of the hum hidden |
| `fits/year.json`, `year.npz` | The settings of the whole year, and the hum at every hour |
| `fits/cost.csv` | Seconds on one core of the machine that ran it, for records of 15 to 365 days |
| `fits/waves.csv`, `pieces.csv`, `silent.csv`, `line.json` | The test on hidden pieces, the silence in December, and the line from the hum to the waves |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/inducing_states.mjs` | Every figure in one module: what the tutorial's page loads |
| `hum.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/) and [`gp-many-functions/`](../gp-many-functions/) |
| `model.py` | The two noise models and the summary |
| `pyproject.toml`, `uv.lock` | The environment of every stage: pyrox, gaussx and JAX, which the default one does not have. A project and not a `needs.txt`, because argminax asks for an older gaussx and only a project can overrule it |
| `fetch_data.py` | How `data/` was made: the open archive of the Southern California Earthquake Data Center, and NOAA's CoastWatch server, both without an account |

```bash
pixi run data-pull --recursive reports/gp-island-hum
pixi run dvc repro reports/gp-island-hum/dvc.yaml      # the fits (about 40 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-island-hum/html/inducing_states.mjs ../pyrox/docs/gp/figures/
```
