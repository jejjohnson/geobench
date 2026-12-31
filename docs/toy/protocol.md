---
title: "Toy tests: a small real check before a big model"
short_title: "Toy tests"
label: "design-toy-tests"
date: "2026-12-22"
---

A toy test puts one claim of the knowledge base to a tiny real dataset, against the simplest rival that could win, in under a minute.
This page is the protocol: what a test may cost, how it is set up, and what its result decides.
It is written for people and for coding agents alike; the commands, step by step, are the `add-toy-test` recipe (`.claude/skills/add-toy-test/SKILL.md`).

## In short

- **One claim, one dataset, one rival, one score.** A test that needs two of any of these is two tests. The one score decides, and a win needs [a margin](#toy-margin); how the answer looks (where the front is, how sharp, at which scale it is wrong) is reported beside it and decides nothing.
- **Small on purpose:** under 50 MB of data, and under a minute on a laptop.
- **Real data, never a simulated toy.** The knowledge base already has simulated results. What it lacks is what happens on a record someone measured.
- **The prediction is written before the score is seen**, and a wrong one stays on the record.
- **The result goes back to the knowledge base**, also when the claim fails.
- **It is a gate.** A method that cannot beat its simple rival here does not move to a large model until we know why.

| To find | See |
| --- | --- |
| a small real dataset, and a test to run on it | [Toy datasets](#toy-candidates): 10 datasets on a map of data shape against number of variables, with 24 tests |
| how hard a problem is, and why | [Complexity scale](#toy-complexity): five reasons rated 1 to 4, and 59 rated problems |
| what the questions become as a problem grows | three walkthroughs: [extremes over Spain](#toy-spain), 20 steps from one station to a dynamical model, [methane](#toy-methane), 21 steps from one curve to one basin, and [the ocean surface](#toy-ocean), 25 steps from one mooring to a forecast |

```{mermaid}
flowchart LR
  A["geoknowledge<br/>a claim about a method"] --> B["the test card<br/>rival, score, limits, prediction"]
  B --> C["geobench<br/>a scenario on a small real record"]
  C --> D{"beats the rival by a margin<br/>on data held out?"}
  D -->|yes| E["may move to a larger model"]
  D -->|no| F["stays here<br/>until we know why"]
  D -->|either way| G["the result, as evidence<br/>beside the claim"]
  G --> A
```

## The limits

| What | Limit | Why |
| --- | --- | --- |
| Data | under 50 MB, downloaded once, with no account or with a free one | it has to fit in memory, and run again anywhere |
| Run time | under 1 minute on a laptop's CPU, without a GPU | a slow check is a check nobody repeats |
| Memory | what a laptop has to spare: reported, with no fixed limit | the first sign that a method will not scale |
| Rival | one baseline, the simplest that could win | beating a weak rival says nothing |
| Score | one, in units a reader knows where it has any | several scores let every method win one of them |
| Hold-out | one way of holding data out, repeated over several splits | one split can give a verdict that another would turn round |
| Write-up | one section on [the results page](../kb/results.md), and no page per method | the comparison is the point |

Whether the tests already in the bench fit your machine, `pixi run budget --seconds 60 --memory-gb 8` says without running them: each is labelled `run`, `unsure` or `skip`, with the reason.
It scales what each test took when it was last timed by how fast your machine is, and it only advises.
A test that was never timed is `unsure`: the knowledge base's formulas are for the size its sentence asks about, not the smaller one a test runs.
Downloading a record is not counted.

A test that will not fit is made smaller (fewer years, a smaller box, fewer random starts), and the scenario says what was cut.
If it still does not fit, it is not a toy test, and it goes to the person who asked before anything is built.

## The test card

The card is filled in before any code is written, and it is what gets agreed on.
Here is the one for tomorrow's rain at Madrid:

| Line | The question it answers | Example |
| --- | --- | --- |
| **Claim** | What does the knowledge base say, and in which entry? | `logistic_regression`: the S shape is assumed, and the fit is poor at the two ends |
| **Data** | Which record, how large, from where? | Madrid Retiro, daily, 1920 to 2024, about 2 MB, GHCN-Daily |
| **Question** | What is estimated, from what? | the chance of rain tomorrow, from today's temperature range |
| **Rival** | What would we use without the method? | how often it rains in that calendar month |
| **Score** | How far off is it? | the Brier score, the mean squared error of the chance |
| **Hold-out** | What does the method never see? | each decade from 1986 on, forecast from the years before it |
| **Pass** | What has to be true? | a better score than the rival's; at the two ends, a chance within 5 points of what happened |
| **Prediction** | What do we expect, and which broken assumption should make it fail? | it passes on the score and fails at the ends |
| **Rating** | How hard is it, and [for which reason](#toy-complexity)? | Data 1, Physics 1, Inference 1, Engineering 1, Evaluation 2: starter |
| **Back** | What does the entry learn? | where along the curve the chance can be trusted |

The measured scores are in [the Madrid section](../kb/results.md) of the results page.

## Choosing a test

A claim is worth a test when the answer would change what we do next: a method we are about to build on, or an assumption a larger model takes for granted.
The most useful claims are in the `hides:` line of a strategy, which says what the method does not tell its user.

We want every shape of data covered, with one variable and with several, before any shape is tested in depth.

| Shape | A rival to start from | A way to hold out |
| --- | --- | --- |
| Time series | tomorrow equals today; the mean of the calendar month; a line across a gap | whole periods, forecast from the years before them; whole gaps |
| Spatial field | weights that fall with distance | whole squares or regions |
| Field in time | the map stays as it is; a line in time at each cell | the last years; holes shaped like clouds or orbits |
| Profile | a straight line between readings | the depths left out |
| Events | the usual rate | whole years, or whole days of flights |

**The hold-out copies the gap the method will meet.**
A sea surface temperature map with random pixels removed is an easy exercise, since each missing pixel has neighbours. A cloud removes all of them at once, and a score on random pixels says little about it.

## What keeps the answer honest

1. **Limits and predictions come first.** They go in the scenario file before the score is seen. A wrong prediction keeps its `predicted:` line, with the reason underneath: that is where we learn most.
2. **At least one variant should fail.** We break an assumption on purpose (a length scale ten times too short, a season left out of the fit). A test that nothing fails cannot tell a good method from a lucky one.
3. **Nothing is fitted on the data held out**, including means, scalings, trends and the settings of a covariance.
4. **The verdict must not hang on an arbitrary choice.** We repeat over seeds, periods or, for squares on a map, where the grid starts. If the verdict turns round, that is the result.
5. **What was added after the first run is said to be.** A second rival or another split is welcome, and marked as such.
6. **A tie is a tie.** "No better than a straight line" is a finding, and it is reported as one.

## What the result decides

| Outcome | For the method | For the knowledge base |
| --- | --- | --- |
| Beats the rival by the margin, and the broken variants fail | it may move to a larger problem | the claim gains a result on real data |
| Ties with the rival (a gain within the margin is a tie, and the variant fails) | the rival is used, because it is cheaper, unless the method gives something the rival cannot (an interval, say) | the size of the difference is recorded |
| Loses | it does not move on until we know why | the failure is recorded beside the claim |
| Wins for the wrong reason (a broken variant passes too) | nothing is decided, and the test is redesigned | nothing changes yet |

(toy-margin)=
### The margin a win needs

With s₁, …, sₙ the skills on the n held-out parts (decades, years, stretches, areas), a win asks for two things: a skill above the scenario's limit over all the cases together, and

$$
\bar{s} > k \, \mathrm{sd}(s_1, \dots, s_n),
$$

with sd their sample standard deviation and k = 1 (`margin_spreads` under `expected:` in the scenario).
Take a forecast of sea surface temperature that beats persistence by 11 % on average over four years. If the gain varies by 5 % from year to year it is a win; if it varies by 15 % it may be the luck of the years.
Without the margin, one of two copies of the same method passes half the time; with it, 7 % of the time ([the comparison](#results-deciding-rule)).

The margin needs a few parts that can be compared. Where they cannot, as for map squares that share stations, the scenario says `margin_spreads: null` and why, and any gain passes.
It says nothing about a scenario whose skill is one number, with no parts.

A number never rewrites a claim on its own: it is recorded beside it as evidence, and a person decides whether the claim changes (see [the design](#design-bench-results)).

## What is reported

Every result comes with what it cost, since time is what a toy test is meant to save:

> **Claim** in one sentence. **Result:** the method's score, the rival's, in how many of the splits it won. **Predictions** that were wrong. **Cost:** run time, download size and time, peak memory. **Next:** move on, or stay, and why.

## What this does not tell us

A pass on one station or one small box says that the method works there.
It does not say that it scales, that it works in another climate, or that it beats a tuned rival.
Those are questions for the larger problem, and the toy test only decides whether they are worth asking.
