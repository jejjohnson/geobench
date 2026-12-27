# Water from three seas, without labels

The figures and numbers of tutorial 7.1 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-groups/): k-means, kernel k-means and spectral clustering. The data are 1,200 pairs of salinity and temperature from Argo floats in the North Pacific, the North Atlantic and the Mediterranean, on twelve days of 2020, between 100 and 1,500 dbar. No method sees which sea a sample is from, but we chose the 15 neighbours after looking at the scores.

| Share of samples in the right group, ten draws of floats and samples | Mean | Worst to best |
|:--|--:|--:|
| k-means | 0.74 | 0.70 to 0.76 |
| k-means, salinity counts 8 times more | 0.84 | 0.79 to 0.98 |
| Mixture of three normal distributions | 0.70 | 0.67 to 0.72 |
| Kernel k-means, RBF, the best of seven lengths (chosen with the seas) | 0.82 | 0.77 to 0.86 |
| Graph of 15 neighbours, spectral clustering | 0.99 | 0.96 to 1.00 |

- **The RBF wants something else.** At its best length, the three seas have a larger sum of squared distances (638) than the groups that kernel k-means finds (596). With the graph as the kernel, the seas reach nearly the bound of the eigenvalues, but kernel k-means finds them from none of 20 random starts (at best 0.62 right).
- **The number of groups**: two halves of the samples agree best with three (0.92), and 0.79 to 0.86 with 2 or 4 to 7. A single draw can say something else.
- **New floats**: 0.97 to 1.00 of their samples get the right group by a vote of 15 old samples, and every profile does.
- **It fails** for the Pacific, the Atlantic and the Indian Ocean between 15 and 50° S (0.41, and 0.33 is guessing): their bands lie on top of each other. Two halves still agree on 0.83.

| File | What it is |
|---|---|
| `data/profiles.npz` | The profiles, tracked with DVC. `fetch_data.py` got them from Argo's public copy on AWS |
| `fits/groups.json` | The numbers of the page |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/groups.mjs` | Every figure in one module: what the tutorial's page loads |
| `groups.py` | The samples, kernel k-means, spectral clustering, a mixture (the graph is that of [`kern-lost-dates/`](../kern-lost-dates/)) |
| `groups.js` | The drawing code. The tools it shares with the series are in [`kern-gulf-stream/`](../kern-gulf-stream/) |
| `check.py` | Against k-means with real means, two rings, and two long groups with known answers |

```bash
pixi run data-pull --recursive reports/kern-three-oceans
pixi run dvc repro reports/kern-three-oceans/dvc.yaml      # the numbers and every figure, two and a half minutes
cp reports/kern-three-oceans/html/groups.mjs ../kernellib/docs/kern/figures/
```
