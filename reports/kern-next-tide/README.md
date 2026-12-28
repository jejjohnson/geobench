# The next tide

The figures and numbers of kernellib's [kernel tutorial 9.2](https://jejjohnson.github.io/kernellib/kern-tides/): the frequencies of a kernel, learned with the gradient of a held-out error. The data are the heights of the tide gauge at San Francisco in 2023, one every three hours. We learn from 60 days and forecast the next 60, for six stretches of the year.

| Way | Error of the next eight weeks (mean of six stretches) |
|:--|--:|
| One RBF | 55.0 cm |
| Nine peaks of the spectrum, nothing learned | 19.6 cm |
| … only the weights learned | 19.2 cm |
| … everything learned, 20 days hidden at a time | 15.4 cm |
| … the same with 10 days hidden at a time | 22.5 cm |
| Ten tides with known frequencies, least squares | 9.9 cm |

- **Random starts fail**: eight of them end between 49 and 54 cm.
- **The errors** are means over the six stretches of the error in the first 56 of the 60 days.

| File | What it is |
|---|---|
| `data/tide.npz` | The heights, tracked with DVC. `fetch_data.py` got them from CoastWatch's public server |
| `fits/fit.json` | The numbers of the page. `fit.py` takes about five minutes on four cores and runs in its own environment (`needs.txt`), since it needs JAX |
| `html/<figure>.html`, `html/tides.mjs` | One figure a file, and the module that the tutorial loads |
| `check.py` | The kernel, the formula for hidden stretches, the gradient and the known tides against cases with a known answer |

```bash
pixi run data-pull --recursive reports/kern-next-tide
pixi run dvc repro reports/kern-next-tide/dvc.yaml
cp reports/kern-next-tide/html/*.mjs ../kernellib/docs/kern/figures/
```
