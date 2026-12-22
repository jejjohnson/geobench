# Background

Why the bench exists, what question it answers, and what its numbers do not say.

## The problem

Take the methane flux of a point source. There is more than one way from a hyperspectral scene to a rate in kg/h, and every step (retrieve the column, convert its units, mask the plume, turn it into a flux) comes with a choice. [GeoKnowledge](https://github.com/jejjohnson/geoknowledge) holds a knowledge base that makes those choices: given a problem stated as a sentence, it selects a plan, and it ranks plans on the errors their methods declare.

A declared error is a claim. In the real world we can rarely check it, since the true rate of a leak, the true sea level between two altimeter tracks or the true temperature under a cloud is exactly what nobody measured. In a world we build ourselves we know the truth, so the claim can be tested.

## The question

For each problem the knowledge base can state, the bench asks two things:

1. **Does the selected plan answer within the tolerance the problem asks for**, when its conditions hold?
2. **Does it fail when a condition it depends on is broken?** A plan that passes with a wrong covariance, or with the plume half under a cloud, was not tested by that condition.

The second is why every scenario comes with variants that are expected to fail. Sea level mapping shows what they buy us: with a length scale assumed twice too long the skill of the map hardly moves (0.80 to 0.78), while the variance it states becomes four times too small. A score on the map alone would have called the two equally good.

## Two traps we build against

**A truth made by the code under test scores nothing.** If the same plume model makes the scene and inverts it, the test only shows that the code agrees with itself (the inverse crime). So the worlds are written here, in NumPy, apart from the libraries they test, and a referee does not share its constants with the plan: the methane referee has its own air, which is how a wrong unit factor can show up at all.

**A pass can be two errors cancelling.** On the methane scenario the mask loses the faint edges of the plume, which pulls the flux low, and a wind estimate 30 % too high pushes it back up. That variant passes, and the scenario says why, rather than counting it as accuracy.

## What the numbers do not say

A result is true of the world that made it, at that world's realism, and no further. The worlds of today are simple on purpose:

| Rung | Who makes the truth | Today |
| --- | --- | --- |
| Toy | a random field whose covariance the method is given exactly | the two mapping scenarios |
| Referee | the simplest model that is still the real physics or statistics | the other nine |
| Independent model | another model, richer than the one the method assumes | none |
| Real truth | the world itself, with a truth measured on the side (a controlled release) | none |

The methane spectrometer is linear in the column and its noise is white; there is no clutter, no radiative transfer and no turbulence. A method that fails in a world this kind has little hope in a real scene, and one that passes has only earned the next rung.

This is also why a bench number never overrules the knowledge base on its own: GeoKnowledge shows it beside the plan, labelled with its scenario and its realism, and a claim changes when a person has reviewed the evidence ([the boundary with the knowledge base](#design-bench-results)).

## Neighbours

The theory of experiments on methods (cards, cubes of cells, baselines) is in the [GeoBench lens](https://github.com/jejjohnson/geostack/blob/main/docs/lenses/geobench.md), and how this repository relates to it, to pipekit-evaluate and to MethaneBench is in [Structure](#design-structure).
