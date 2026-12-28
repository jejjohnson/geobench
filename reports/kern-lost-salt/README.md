# Salinities from broken sensors

The figures and numbers of tutorial 7.2 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-salt/): anomaly detection with a one-class model. The data are 108,852 pairs of salinity and temperature as Argo floats sent them (North Pacific and North Atlantic, two days in each of four months of 2012 to 2021, 100 to 1,500 dbar), and whether an expert rejected the salinity later (6,418 of them). We learn from 1,000 good samples of early floats, and test on new floats of 2017 to 2021.

| Rejected samples found with 5 % false alarms, ten draws | North Pacific | Worst to best | North Atlantic |
|:--|--:|--:|--:|
| Salinity alone | 0.23 | 0.21 to 0.28 | 0.32 |
| Ellipse (Mahalanobis) | 0.19 | 0.15 to 0.22 | 0.41 |
| Density, length by likelihood | 0.32 | 0.27 to 0.43 | 0.40 |
| Part that the data don't explain (GP variance), length 0.4 | 0.37 | 0.33 to 0.44 | 0.42 |
| One-class, length chosen with good samples alone | 0.38 | 0.27 to 0.46 | 0.44 |

- **The planned share is broken on new floats**: 5 % planned, 3 % of the samples that we learn from, 8 % of other early floats, 10 % of new ones. Planning less than 5 % hardly changes this.
- **More than half can't be found**: 56 % of the rejected samples lie inside the boundary, and with 30 % false alarms one still finds only 58 %.
- **Rejected samples among those that we learn from** do little harm: with 10 % of them, one-class goes from 0.40 to 0.35 (three draws).
- **Whole profiles** (the middle score of a profile) help the ellipse in the Pacific (0.39) and not the boundary (0.39).

Not used: hourly Gulf buoys and hurricanes, where every method is as good as looking at the pressure alone.

| File | What it is |
|---|---|
| `data/readings.npz` | The samples, tracked with DVC. `fetch_data.py` got them from Argo's public copy on AWS |
| `fits/salt.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/salt.mjs` | Every figure in one module: what the tutorial's page loads |
| `salt.py` | The split by floats, the one-class model, and the other scores |
| `salt.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The one-class model against the conditions of its optimum, and cases with a known answer |

```bash
pixi run data-pull --recursive reports/kern-lost-salt
pixi run dvc repro reports/kern-lost-salt/dvc.yaml      # the numbers and every figure, two and a half minutes
cp reports/kern-lost-salt/html/salt.mjs ../kernellib/docs/kern/figures/
```
