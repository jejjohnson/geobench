# Minima: cold nights and low flows in Zaragoza

The fits and figures of tutorial 2.3 of the extremes series in pyrox (`docs/xtreme/xev_minima.md`): minima. We take the coldest night of 75 winters at Zaragoza airport and the lowest flow of the Ebro in 28 years, flip their sign, and fit the GEV of tutorial 1.1. Then we ask what a law of maxima doesn't know about them: where the year has to be cut, and that a river can't run below zero.

The nights are NOAA's (GHCN-Daily, SP000009434). NOAA has no February in 14 of the winters, and there AEMET's coldest night of the month stands in (station 9434). The flow is that of CAMELS-ES, gauge 9011, which has it in steps of 4.7 m³/s. The first figure is GeoBench's standard plot of yearly maxima (`geobench.figures.standard.extremes.yearly_maxima`), upside down.

| Minimum | Law | Once in 100 years |
|---|---|--:|
| coldest night, 1952 to 2026 | GEV of −x | −10.8 °C (−13.0 to −9.7) |
| the same, 1952 to 1988 | GEV of −x | −12.4 °C (−17.5 to −10.4) |
| the same, 1989 to 2026 | GEV of −x | −9.3 °C (−12.2 to −8.2) |
| lowest 7-day flow | GEV of −x | 14.9 m³/s (1.4 to 19.5) |
| | the same, with a floor at zero | 16.2 m³/s (10.9 to 19.7) |
| | GEV of −log x | 15.8 m³/s (8.8 to 19.6) |

On 300 simulated records of 28 years, from a law with a floor whose 100-year flow is 15.4 m³/s:

| Law | Truth inside the 90 % range | Ranges that go below zero | Typical error |
|---|--:|--:|--:|
| GEV of −x | 86 % | 81 % | 5.5 m³/s |
| with a floor at zero | 92 % | 0 % | 2.2 m³/s |
| GEV of −log x | 91 % | 0 % | 3.1 m³/s |

What came out:

- **Cut the year where the minimum can't be.** With years that start in January, 13 winters give two minima and 13 give none.
- **The level itself hardly notices:** −11.0 °C with calendar years, −10.8 °C with winters.
- **Forgetting the flip isn't visible in the bulk.** The law of maxima fits the winters nearly as well (0.9 nats), but its 100-year night is 0.3 °C too warm and it rules out winters above 0.2 °C.
- **A river has a floor, and the law has to be told.**
- **The nights have warmed** by 0.45 °C in ten years. Of the 38 later winters, one passed the 10-year level of the first half, where 3.8 were expected.

| File | What it does |
|---|---|
| `fetch_data.py` | Gets the nights and cuts the river out of CAMELS-ES (400 MB), by hand |
| `minima.py` | The two records, their minima, and the posterior on a grid |
| `fit.py` | Everything the page says about the records. Half a minute |
| `judge.py` | The three laws of the river on simulated records. A minute on four cores |
| `check.py` | The minima in three ways, and NUTS against the grid. By hand |
| `draw.py`, `ebro.js` | The five figures |

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-ebro-minima/html/minima.mjs ../pyrox/docs/xtreme/figures/
```

Sources: Menne et al. (2012), https://doi.org/10.7289/V5D21VHZ, AEMET, and CAMELS-ES, https://doi.org/10.5281/zenodo.15040948 (CC BY 4.0), whose flows are those of the yearbook of gauges of CEDEX.
