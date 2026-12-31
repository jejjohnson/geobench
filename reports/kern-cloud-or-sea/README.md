# Sea, low cloud or high cloud

The figures and numbers of tutorial 5.3 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-sky/): a classifier from kernel ridge regression, one against the rest, with least squares or the squared hinge. The pixels are those of [`kern-split-window/`](../kern-split-window/), GOES-16 with drifting buoys, now with the cloudy ones: 20,883 on twelve days of 2021. The label is how much colder than the buoy the satellite is after a correction for the damp air: less than 2 °C is sea, more than 12 °C is a high cloud. 1,000 pixels are known, and each day is guessed from the known pixels of the others, which also choose the length and the ridge.

| Classifier | Wrong | Low clouds found |
|:--|--:|--:|
| Two cuts in the temperature | 25.0 % | 52 % |
| One straight line on 0, 1, 2 with two cuts | 21.9 % | 54 % |
| Straight line, least squares | 22.3 % | 48 % |
| Straight line, squared hinge | 20.0 % | 53 % |
| RBF, least squares | 17.9 % | 68 % |
| RBF, squared hinge | 18.2 % | 68 % |
| RBF that guesses the °C, cut at 2 and 12 | 19.7 % | 77 % |

- **Sea or cloud only:** RBF 9.5 % wrong, the agency's mask 10.6 %. The labels are ours, so this favours the RBF.
- **Near the limits:** 17 % of the pixels are within 1 °C of 2 or 12 °C, and 40 % of them are wrong. Of the others it is 14 %.
- **The map** of 15 March 2021 (that day left out) agrees with the agency's mask on 90 % of the pixels for the RBF, and on 74 % for the straight line.

| File | What it is |
|---|---|
| `data/scene.npz` | A piece of one picture in five channels, from `fetch_data.py`, which names the source |
| `fits/sky.json`, `fits/guesses.npz` | The numbers of the page, and the maps |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/sky.mjs` | Every figure in one module: what the tutorial's page loads |
| `sky.py` | The columns, the labels, the two losses |
| `sky.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | The formulas against slow versions of themselves |

```bash
pixi run data-pull --recursive reports/kern-cloud-or-sea reports/kern-split-window
pixi run dvc repro reports/kern-cloud-or-sea/dvc.yaml      # the numbers (70 seconds on four cores) and every figure
cp reports/kern-cloud-or-sea/html/sky.mjs ../kernellib/docs/kern/figures/
```
