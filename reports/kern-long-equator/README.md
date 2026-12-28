# How far the equator reaches

The figures and numbers of kernellib's [kernel tutorial 9.1](https://jejjohnson.github.io/kernellib/kern-lengths/): the lengths of a kernel, learned with the gradient of a held-out error. The data are the temperatures at 100 m of 4,130 Argo profiles (658 floats) between 20° S and 20° N in the Pacific, November and December 2023. 200 whole floats judge, and we learn from 1,000 profiles of the others.

| Question | Answer (means of five draws) |
|:--|:--|
| One length, or one for each direction? | 1.44 °C with 810 km, 1.16 °C with 3,570 km from east to west and 570 km from north to south |
| Do the day and the hour help? | No: 1.17 °C. The length of the hour runs to its limit |
| What does the gradient save? | It is at 1.27 °C after the work of 18 to 35 solves; 200 random guesses end at 1.32 °C |
| How many profiles do the dials need? | With 50, four lengths have 2.49 °C and two have 2.19 °C; from 100 on they are alike |

- **The valley is flat**: from east to west, the five draws give between 2,500 and 5,300 km, with equally good maps.
- **The held-out error** leaves out whole floats, from the blocks of one inverse. The mean is taken away once, before that.

| File | What it is |
|---|---|
| `data/floats.npz` | The temperatures and the land of the maps, tracked with DVC. `fetch_data.py` got them from Argo's public copy on AWS |
| `fits/fit.json` | The numbers of the page. `fit.py` takes about eight minutes and runs in its own environment (`needs.txt`), since it needs JAX |
| `html/<figure>.html`, `html/lengths.mjs` | One figure a file, and the module that the tutorial loads |
| `check.py` | The formula against fits without each float, and the gradient against small steps |

```bash
pixi run data-pull --recursive reports/kern-long-equator
pixi run dvc repro reports/kern-long-equator/dvc.yaml
cp reports/kern-long-equator/html/*.mjs ../kernellib/docs/kern/figures/
```
