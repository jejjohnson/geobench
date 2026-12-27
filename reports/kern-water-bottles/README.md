# One matrix, four verbs

The figures and numbers of tutorial 1.2 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-verbs/): 597 water bottles off southern California, one kernel matrix between them, and four questions that it answers when we average it, solve with it, decompose it or differentiate the result. The average uses the same kernel on all 2,261 bottles of 2012 and 2015.

- **Average:** the water of autumn 2015 was not that of autumn 2012. The squared distance is 0.034, the largest of 5,000 shuffles of whole stations 0.013. Between two halves of 2012 the test finds no difference (0.001, p = 0.91).
- **Solve:** nitrate from temperature and salinity, 1.03 µmol/kg off at hidden stations. A cubic polynomial 1.29, a plane 2.20, temperature alone 2.26. In 2015 the same weights are off by 1.92.
- **Decompose:** the first component holds 35 % of the matrix and 88 % of the nitrate, which it has never seen.
- **Differentiate:** below 15 °C nitrate falls by 2 to 3 µmol/kg for one degree and rises by 1 to 2 for 0.1 of salinity. Above, both are zero on average.

| File | What it is |
|---|---|
| `data/` | The bottles of two cruises and the coast, from `fetch_data.py`, which names the sources |
| `fits/verbs.json` | The numbers of the page, one block for each verb |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/verbs.mjs` | Every figure in one module: what the tutorial's page loads |
| `model.py` | The matrix and the four verbs |
| `verbs.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The four verbs against slow versions of themselves |

```bash
pixi run data-pull --recursive reports/kern-water-bottles
pixi run dvc repro reports/kern-water-bottles/dvc.yaml      # the numbers and every figure (seconds)
cp reports/kern-water-bottles/html/verbs.mjs ../kernellib/docs/kern/figures/
```
