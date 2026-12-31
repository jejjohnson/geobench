# Salinity from temperature: one kernel for two outputs

The figures and numbers of tutorial 2.6 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-output/): the number of the output is an input, too. The data is the temperature and salinity of [`kern-ligurian-sea/`](../kern-ligurian-sea/).

We see the temperature of every cruise, and the salinity of one cruise in six. The error at the other cruises, over all six ways to choose, on the scale of the salinity:

| Method | 10 m | 600 m | 800 m |
|:--|--:|--:|--:|
| correlation of the two | 0.10 | 0.99 | 0.98 |
| mean of the known salinities | 0.150 | 0.0248 | 0.0219 |
| straight lines in time | 0.141 | 0.0142 | 0.0121 |
| each output alone | **0.133** | 0.0142 | 0.0120 |
| one shared pattern (rank 1) | 0.152 | 0.0060 | 0.0049 |
| a shared pattern and one of its own (rank 2) | 0.134 | 0.0059 | 0.0044 |
| a shared pattern, and a shared part of each cruise | 0.152 | 0.0054 | 0.0049 |
| a line through temperature and salinity | 0.152 | 0.0044 | 0.0043 |
| coarse and fine: the line, plus a fit of what is left | 0.137 | **0.0042** | **0.0040** |

| File | What it is |
|---|---|
| `fits/output.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/output.mjs` | Every figure in one module: what the tutorial's page loads |
| `output.py` | The kernel for two outputs, and the five models |
| `output.js` | The drawing code |
| `check.py` | The kernel against a Kronecker product, and "coarse and fine" against its two steps |

```bash
pixi run data-pull --recursive reports/kern-salt-from-heat reports/kern-ligurian-sea
pixi run dvc repro reports/kern-salt-from-heat/dvc.yaml      # the numbers and every figure (seconds)
cp reports/kern-salt-from-heat/html/output.mjs ../kernellib/docs/kern/figures/
```
