# Distances for 100,000 points

The figures and numbers of tutorial 3b.4 of kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/kern-crowd/): the memory, the rounding and the neighbours. The points are 97,679 readings of the sea level from six satellites over the southwest Atlantic, 11 to 16 June 2022.

Error of a distance in float32, for one reading and the next one on the same track (6.4 km):

| Way | Typical | Largest |
|:--|--:|--:|
| ‖x‖² + ‖x′‖² − 2x·x′ | 0.39 km | 1.33 km |
| The same, with the mean taken out | 0.03 km | 0.27 km |
| Subtract first | 0.0001 km | 0.0006 km |

Error of the guess for the hidden satellite (Sentinel-3B, 3,230 places) from its nearest neighbours: 4.83 cm with one, 4.11 with 20, 3.81 with 80, 3.72 with 320.

| File | What it is |
|---|---|
| `data/tracks.npz` | The readings (`fetch_data.py`) |
| `fits/points.json` | The numbers of the page |
| `fits/clock.json` | Seconds for the neighbours of N points; they change with the machine |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/crowd.mjs` | Every figure in one module: what the tutorial's page loads |
| `points.py` | Four ways to compute a distance, the neighbours and the guess |
| `crowd.js` | The drawing code |
| `check.py` | All of them against their definitions |

```bash
pixi run data-pull --recursive reports/kern-many-points
pixi run dvc repro reports/kern-many-points/dvc.yaml      # the numbers and every figure, about five minutes
cp reports/kern-many-points/html/crowd.mjs ../kernellib/docs/kern/figures/
```
