# Methods

How a scenario is built, run and scored. The numbers it leads to are on [the results page](../kb/results.md); the example throughout is the methane point source, `permian_point_source_v1`.

## From a truth to a verdict

```{mermaid}
flowchart LR
  S["scenario<br/>configs/scenarios/*.yaml"] --> R["referee<br/>makes the truth"]
  R --> O["observer<br/>simulates the instrument"]
  O -->|only what the solver may see| P["plan<br/>selected by the knowledge base"]
  P --> C["score<br/>against the truth"]
  R -->|the truth| C
  C --> M["metrics file<br/>results/metrics/kb/"]
```

1. **The referee makes the truth.** It is the simplest model that still holds the real physics or statistics: a Gaussian plume, a random field of known covariance, a linear system, an extreme-value distribution. Its settings are in the scenario's `truth` block (here a source of 500 kg/h, a wind of 3 m/s, and the temperature and pressure of the air).
2. **The observer simulates the instrument.** For methane it is a linear spectrometer of 50 channels with a retrieval noise of 40 ppm m; for sea level it is four altimeters along their tracks.
3. **The plan runs on the observations.** The knowledge base selects it from the scenario's sentence. The plan receives only what the scenario lists under `visible_to_solver` (here the scene, the unit absorption spectrum and a wind estimate).
4. **The answer is compared with the truth**, against the tolerance the scenario sets.

## Variants

A scenario runs once per variant. The first is the problem as stated, and most of the others change one thing about it (a wind estimate 30 % low, a cloud over one side of the plume). Each names what it tests and says beforehand whether the plan should pass. The scenario fails only when an outcome is not the one expected, so a plan that survives a broken condition is flagged as much as a plan that misses its tolerance.

## Scores

The score depends on the kind of answer the problem asks for:

| The answer is… | We score | A variant passes when |
| --- | --- | --- |
| a number (a flux) | its relative error | it is within the tolerance |
| a map with error bars | skill (the share of the field's variance explained) and calibration (mean squared error over the variance the map states; 1 when the error bars are right) | both are within the scenario's limits |
| yes or no (is there a plume) | the share of "yes" over many scenes that differ only in their noise | it is on the right side of a limit |
| an interval (a year's emissions, a probability ratio) | how often it holds the truth over many simulated records | it does so about as often as it claims |
| a curve, an error estimate, a forecast's verdict | its distance from the one the referee gives | it is within the scenario's limit |

Skill and calibration are separate on purpose, since a wrong covariance barely changes a map and ruins its error bars. A yes-or-no answer, an interval and an error bar cannot be judged on a single draw, so those scenarios average over many.

## Seeds

All randomness comes from a generator seeded from the scenario file. Where one draw says too little, the scenario's `measure` block repeats the baseline over several noise seeds for each strategy we want to compare, and the metrics file keeps the minimum, the maximum and the mean. Over eight seeds the cross-sectional flux lands between −18 % and −6 %: the error has the same sign every time, so it is a bias (it comes from the mask), and averaging more scenes would not remove it.

## Backends

A plan's steps can be run by different code. Every scenario runs the steps as the knowledge base states them (in NumPy, or in NumPyro where the plan is a probabilistic model), and three of them also run with the GeoStack libraries. When both exist they are held to the same verdicts, which tests the libraries against the notation as well as the plan against the truth.

## What pins a number

| What could change it | Pinned by |
| --- | --- |
| the bench's code and the scenario | `dvc.lock`, which hashes them for every stage |
| the knowledge base and the GeoStack libraries | two submodules, with their commits in `configs/knowledge_base.yaml` |
| every other package | `pixi.lock` |
| the draws | the seeds in the scenario |

The metrics files are committed next to `dvc.lock`, so one commit holds the whole provenance, and GeoKnowledge copies them with that commit ([Bench results](#design-bench-results)).

## Costs

Accuracy is half of a choice between methods, and the other half is what they cost. A cost batch (`configs/costs/`) times strategies at the sizes the problems ask for, in rounds minutes apart, and measures the machine's arithmetic rate beside them, so that GeoKnowledge can fit the constants of its cost formulas without mistaking a slow machine for a slow method.
