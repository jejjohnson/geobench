# GeoBench

GeoBench puts methods to worlds whose truth we know. It builds a world, simulates what an instrument sees of it, runs a method on those observations and scores the answer against the truth, so a method's claimed error becomes a measured one.

It is the gate between the methods GeoStack implements and what the GeoKnowledge knowledge base may claim about them. How the four repositories (GeoKnowledge, GeoBench, GeoStack and geoapps) fit together is on the [system map](https://jejjohnson.github.io/geostack/system-map), the entry page they share.

## What is here today

- **Sixteen scenarios** (methane plumes and columns, sea level maps, currents, cloud gaps, forecasts, heatwaves, and four that put a new method to its rival), each with a known truth and a few variants that say in advance whether the method should pass. All 63 variants behave as their scenario expects.
- **Four cost batches** that time 43 strategies of the knowledge base at the sizes its problems ask for.
- **Every number pinned to a commit**: each scenario is a DVC stage that writes a committed metrics file, so one commit says which scenario, which knowledge base and which libraries made it.

Every scenario but one still sits on the first rungs of realism: the truth comes from a simple referee or a random field. The one on the Florida Current withholds days from a real record.

## Where to go

| You want to… | Read |
| --- | --- |
| Browse the problems, their data and the scores of each method, with interactive maps | [GeoBench browser](apps/browser.md) |
| Run a scenario yourself | [Getting started](tutorials/getting_started.md) |
| See what the bench measured, variant by variant | [What the bench measured](kb/results.md) |
| Know why the bench exists and what it does not claim | [Background](notes/background.md) |
| Know how a scenario is built, run and scored | [Methods](notes/methods.md) |
| Try a method on tiny real data first, or have an agent do it | [Toy tests](toy/protocol.md) |
| Know how the code is organised, and why | [Structure](design/structure.md) and [Bench results](design/bench_results.md) |
| Find a function before writing one | [Capability index](api/capabilities.md) |
