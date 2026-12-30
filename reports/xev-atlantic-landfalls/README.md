# Hurricanes that reach the United States

The fits and figures of tutorial 15.1 of the extremes series in pyrox (`docs/xtreme/xev_homogeneous_poisson.md`): the homogeneous Poisson process. We count the hurricanes that reached the United States in the 126 seasons from 1900 to 2025, give them one constant rate, and ask what it says about counts, gaps and the 11.8 years without a major one.

The landfalls are the marks of NOAA's best tracks in IBTrACS: the first one of each hurricane on the coast of the contiguous states, with 64 knots or more. The wind is that of its strongest landfall there, so Katrina is a major hurricane with the date on which it reached Florida, four days earlier. **IBTrACS has no marks at all from 1976 to 1982**, and Frederic and Allen would be missing. There the track itself says where it reached land, which adds six hurricanes. In the other years the two ways agree on 187 hurricanes, 12 have only a mark and 4 only a track (`fetch_data.py` prints it).

| | All hurricanes | Major ones (96 knots or more) |
|---|--:|--:|
| landfalls | 205 | 70 |
| rate, a season | 1.63 (1.45 to 1.82) | 0.56 (0.46 to 0.68) |
| variance over mean of the counts | 1.15 (up to 1.22 is usual) | 1.08 |
| seasons without any, and expected | 29, 25 | 73, 72 |
| first half and second half | 109, 96 | 38, 32 |
| longest wait | 3.0 years | 11.8 years |
| chance of it, for one gap | 0.7 % | 0.14 % |
| chance of it, somewhere in 126 years | 76 % | 10 % |

What came out:

- **A constant rate is enough for the counts.** Nothing in 126 seasons speaks against it.
- **The long wait is no proof of anything.** One gap in 700 is that long, but a record of 126 years has 70 of them.
- **By the calendar the gaps aren't exponential,** since hurricanes come from June to November. On a clock that runs only when hurricanes come, they are.
- **The whole basin has no constant rate:** 5.6 hurricanes a season from 1966 to 1995, and 7.7 since then.
- **A rate that varies makes the ranges too narrow.** With counts that spread twice as much as a Poisson law allows, a 90 % range of the rate holds the truth in 77 % of the records.

| File | What it does |
|---|---|
| `fetch_data.py` | Gets the landfalls and the hurricanes of the basin out of IBTrACS (58 MB), by hand |
| `storms.py` | Counts, gaps, and the gamma posterior of the rate |
| `fit.py` | Everything the page says about the record. Ten seconds |
| `judge.py` | The ranges on simulated records, with a rate that is constant and one that isn't |
| `check.py` | NUTS against the closed form, and pyrox-xtreme's sampler against the long wait. By hand |
| `draw.py`, `hurricanes.js` | The four figures |

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-atlantic-landfalls/html/homogeneous_poisson.mjs ../pyrox/docs/xtreme/figures/
```

Source: IBTrACS v04r01, https://doi.org/10.25921/82ty-9e16, whose Atlantic tracks and marks are those of HURDAT2 (Landsea and Franklin 2013).
