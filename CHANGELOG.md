# Changelog

## [0.1.0](https://github.com/jejjohnson/geobench/compare/geobench-v0.0.2...geobench-v0.1.0) (2026-12-26)


### ⚠ BREAKING CHANGES

* **kb:** a scenario scored on held-out parts states margin_spreads under expected, and eight variants that passed now fail.

### Features

* draw the figures of a mapping method and check published scores ([#98](https://github.com/jejjohnson/geobench/issues/98)) ([d997488](https://github.com/jejjohnson/geobench/commit/d9974888c1e5afd3c7b30da1ee6a1b0bdc7c7ed4))
* **figures:** add the 20 standard plots of a report ([#102](https://github.com/jejjohnson/geobench/issues/102)) ([0808369](https://github.com/jejjohnson/geobench/commit/0808369a7c95ad778d07d16b30582508649929f0))
* **figures:** add the fitted curve with its band to the default plots, and ridge and extremes plots ([#150](https://github.com/jejjohnson/geobench/issues/150)) ([a48789d](https://github.com/jejjohnson/geobench/commit/a48789d9633289d43b699645de177d3745ce600b))
* **kb:** ask a win for a margin over luck ([#87](https://github.com/jejjohnson/geobench/issues/87)) ([eb15a13](https://github.com/jejjohnson/geobench/commit/eb15a138d01c7d52544523ab934e5b1e67c4bdd4))
* **kb:** forecast the climate indices together, and fit the global temperature ([#82](https://github.com/jejjohnson/geobench/issues/82)) ([10ec2a1](https://github.com/jejjohnson/geobench/commit/10ec2a11eaad2e49ef12a45f9ba0f26d72aff655))
* **kb:** forecast the florida current's days ahead by an average that forgets ([#84](https://github.com/jejjohnson/geobench/issues/84)) ([4dc622f](https://github.com/jejjohnson/geobench/commit/4dc622f8569b55d5ae7ea82b353890c36843e328))
* **kb:** group the permian plumes into leaks, and size the large ones ([#83](https://github.com/jejjohnson/geobench/issues/83)) ([42f6970](https://github.com/jejjohnson/geobench/commit/42f69703c7a5a7498838bb2207a4332151b4b950))
* **kb:** put four methods from särkkä's group to their rivals ([#73](https://github.com/jejjohnson/geobench/issues/73)) ([0c0a33d](https://github.com/jejjohnson/geobench/commit/0c0a33dac55f757b330ac856cfe308208a6cff1a))
* **kb:** put the height of the gulf stream to three tests ([#85](https://github.com/jejjohnson/geobench/issues/85)) ([152f763](https://github.com/jejjohnson/geobench/commit/152f7636c99293e48c3fc82289d55211dfd5def8))
* **kb:** score five methods on the madrid retiro record ([#74](https://github.com/jejjohnson/geobench/issues/74)) ([6e3fb46](https://github.com/jejjohnson/geobench/commit/6e3fb4672abdd94bf5a5f8ff663a8b19a18ccdd1))
* **kb:** score whether a methane leak seen once is seen again ([#105](https://github.com/jejjohnson/geobench/issues/105)) ([47e0573](https://github.com/jejjohnson/geobench/commit/47e0573b97c1718f27709f385d174e11bd493e34))
* **kb:** test a spline and a gaussian process on one argo float ([#79](https://github.com/jejjohnson/geobench/issues/79)) ([ae44c5e](https://github.com/jejjohnson/geobench/commit/ae44c5e7fd227b156b49a5ec9844f77288945bcb))
* **kb:** test the kalman smoother on the florida current record ([#71](https://github.com/jejjohnson/geobench/issues/71)) ([1f3b1ca](https://github.com/jejjohnson/geobench/commit/1f3b1ca8533702844a33a42e94940c8ad0c68989))
* **kb:** test three claims about maps on the spanish station network ([#76](https://github.com/jejjohnson/geobench/issues/76)) ([32c21cc](https://github.com/jejjohnson/geobench/commit/32c21cc810c94f9747be932acf91e0c6a61fecd8))
* **kb:** test two pattern methods on gulf stream temperature maps ([#77](https://github.com/jejjohnson/geobench/issues/77)) ([eb27ba6](https://github.com/jejjohnson/geobench/commit/eb27ba67d4d91db9a9c7948b55f31694a0326acd))
* map sea level faster, without repeating solves and first guesses ([#164](https://github.com/jejjohnson/geobench/issues/164)) ([8d57635](https://github.com/jejjohnson/geobench/commit/8d57635676f92f437372ea79e7f2aea9603ded1a))
* **mapping:** fit 4DVarQG with twice the steps ([#138](https://github.com/jejjohnson/geobench/issues/138)) ([b3169c9](https://github.com/jejjohnson/geobench/commit/b3169c96be78709401e970f691b65e6ed63d7355))
* **mapping:** keep QG off the land and map a basin-wide rise first ([#127](https://github.com/jejjohnson/geobench/issues/127)) ([96c64f2](https://github.com/jejjohnson/geobench/commit/96c64f2898ace3d8013eb6dac740c484db1ee9df))
* **mapping:** map in patches with a run for each class, and say no anomaly under ice ([#148](https://github.com/jejjohnson/geobench/issues/148)) ([692c8fc](https://github.com/jejjohnson/geobench/commit/692c8fc545261827ff67d7817c6913ab2df76e84)), refs [#139](https://github.com/jejjohnson/geobench/issues/139) [#140](https://github.com/jejjohnson/geobench/issues/140)
* **mapping:** map sea level by nudging qg back and forth, as BFN-QG does ([#120](https://github.com/jejjohnson/geobench/issues/120)) ([77fb4d5](https://github.com/jejjohnson/geobench/commit/77fb4d553fceead11e335d5f280d8435954f7ddc))
* **mapping:** map sea level from real altimeters by optimal interpolation ([#108](https://github.com/jejjohnson/geobench/issues/108)) ([beb714f](https://github.com/jejjohnson/geobench/commit/beb714fb4ab317c35a2cd628ccadc5bc6bccfc0e))
* **mapping:** map sea level with a reduced-order 4d-var around qg ([#116](https://github.com/jejjohnson/geobench/issues/116)) ([42c07aa](https://github.com/jejjohnson/geobench/commit/42c07aa65f01eb7488d83265963d46f72df9905b))
* **mapping:** map sea level with dynamic interpolation, as DYMOST does ([#117](https://github.com/jejjohnson/geobench/issues/117)) ([a9c0c8a](https://github.com/jejjohnson/geobench/commit/a9c0c8a441aebcdef5fbb9b0753d4b4b3298296c))
* **mapping:** map sea level with wave packets, as MIOST does ([#112](https://github.com/jejjohnson/geobench/issues/112)) ([9945445](https://github.com/jejjohnson/geobench/commit/994544541d1970c0d206dd6b3fb69fdfd5ed0f0c))
* **mapping:** map the 2019 Gulf Stream with the 2021a settings ([#160](https://github.com/jejjohnson/geobench/issues/160)) ([4b57015](https://github.com/jejjohnson/geobench/commit/4b570150a55d117c35bdc8ce8bb71a424a469450))
* **mapping:** map the western mediterranean with four methods ([#137](https://github.com/jejjohnson/geobench/issues/137)) ([a8c95ef](https://github.com/jejjohnson/geobench/commit/a8c95efbade2cafee1b76d31d83cdedcab6d4724))
* **mapping:** map the whole mediterranean over 2017 ([#151](https://github.com/jejjohnson/geobench/issues/151)) ([d37c4fb](https://github.com/jejjohnson/geobench/commit/d37c4fb3dd8cf44940198ddf85bc7f8695f2c7f5))
* name the task of every sea level map, and put the 2017 benchmark in the pipeline ([#133](https://github.com/jejjohnson/geobench/issues/133)) ([1d8fef6](https://github.com/jejjohnson/geobench/commit/1d8fef6282ef6bfe4496c66c97eee1bb874eb97d))
* **reports:** add a lost buoy, pathwise samples in the tasman sea ([#130](https://github.com/jejjohnson/geobench/issues/130)) ([201585a](https://github.com/jejjohnson/geobench/commit/201585aa2bf2c69d8014e9a2eb8a3f6ff1242531))
* **reports:** add a shipping lane from random rows, tutorial 8.5 ([#132](https://github.com/jejjohnson/geobench/issues/132)) ([9881215](https://github.com/jejjohnson/geobench/commit/9881215a8c07f44b0716cdf29fad2aefc48a08bf))
* **reports:** add a spring bloom under clouds, tutorial 8.4 ([#131](https://github.com/jejjohnson/geobench/issues/131)) ([bc0abb5](https://github.com/jejjohnson/geobench/commit/bc0abb5429c8e9f45dcfce1e327fe9c195dcd3bb))
* **reports:** add matheron's rule on the sea floor ([#125](https://github.com/jejjohnson/geobench/issues/125)) ([fccd932](https://github.com/jejjohnson/geobench/commit/fccd932d426594682ab697e33a71124eaa540dc3))
* **reports:** add the argo floats that drift, tutorial 8.3 ([#128](https://github.com/jejjohnson/geobench/issues/128)) ([2b9f623](https://github.com/jejjohnson/geobench/commit/2b9f623d12ff2a40f32b0d025debd1fa1762a09c))
* **reports:** add the buoy of tutorial 9.5, two looks a day ([#145](https://github.com/jejjohnson/geobench/issues/145)) ([7bf1aaf](https://github.com/jejjohnson/geobench/commit/7bf1aaf1403cb8bfc570afa7d21882ac78e172dc))
* **reports:** add the coast of gp tutorial 6.3 ([#119](https://github.com/jejjohnson/geobench/issues/119)) ([3ee6c40](https://github.com/jejjohnson/geobench/commit/3ee6c403edad6d4118f52283937b11a9f96a786e))
* **reports:** add the cold wake of a hurricane, tutorial 10.2 ([#156](https://github.com/jejjohnson/geobench/issues/156)) ([ea3bd37](https://github.com/jejjohnson/geobench/commit/ea3bd377013e39fa76e2be92b0324b73a565a436))
* **reports:** add the data, fits and figures of gp tutorial 4.2 on areas ([#110](https://github.com/jejjohnson/geobench/issues/110)) ([808e402](https://github.com/jejjohnson/geobench/commit/808e4026142b6c6d3cfcc7e4e9831a4724470013))
* **reports:** add the dust cloud with a gap between two passes ([#144](https://github.com/jejjohnson/geobench/issues/144)) ([39026be](https://github.com/jejjohnson/geobench/commit/39026be7332db6ed7b1aacc30b352972418c01f8))
* **reports:** add the equatorial waves of gp tutorial 5.3 ([#115](https://github.com/jejjohnson/geobench/issues/115)) ([2ee8dd4](https://github.com/jejjohnson/geobench/commit/2ee8dd44e9ede5b02709161e34c69cc847043722))
* **reports:** add the markov chain of gp tutorial 4.1 ([#109](https://github.com/jejjohnson/geobench/issues/109)) ([54f58f5](https://github.com/jejjohnson/geobench/commit/54f58f54929f42cac3fa88edd23624d908978e55))
* **reports:** add the ozone hole of one day, tutorial 9.1 ([#146](https://github.com/jejjohnson/geobench/issues/146)) ([880e1ae](https://github.com/jejjohnson/geobench/commit/880e1ae80fb813bed13d90fd55cb006443d99a82))
* **reports:** add the periodic grid of gp tutorial 5.1 ([#114](https://github.com/jejjohnson/geobench/issues/114)) ([c3eda36](https://github.com/jejjohnson/geobench/commit/c3eda3615b7657d6628abc81bc1349ed03968817))
* **reports:** add the plume of the amazon, for tutorial 10.1 ([#152](https://github.com/jejjohnson/geobench/issues/152)) ([0769949](https://github.com/jejjohnson/geobench/commit/07699496b2b6338975491d62974923dadde83de2))
* **reports:** add the polar warming of january 2021, for tutorial 10.5 ([#155](https://github.com/jejjohnson/geobench/issues/155)) ([3b5275d](https://github.com/jejjohnson/geobench/commit/3b5275d54d5259b38ceb148417a37b0f46ac5eb6))
* **reports:** add the priors made of waves of tutorial 9.4 ([#142](https://github.com/jejjohnson/geobench/issues/142)) ([02e1dfc](https://github.com/jejjohnson/geobench/commit/02e1dfcdbe2541b9052b5f673752a4674e36e8d8))
* **reports:** add the red tide off florida for gp tutorial 11.1 ([#159](https://github.com/jejjohnson/geobench/issues/159)) ([8994788](https://github.com/jejjohnson/geobench/commit/8994788203992ae997d506d294417bf0b067b1f9))
* **reports:** add the river in the sky, for tutorial 10.3 ([#157](https://github.com/jejjohnson/geobench/issues/157)) ([d12e54e](https://github.com/jejjohnson/geobench/commit/d12e54eb8ce6cbd288d6636135e8edaf6e29000d))
* **reports:** add the sea ice of tutorial 9.6, one small gp per window ([#147](https://github.com/jejjohnson/geobench/issues/147)) ([cafecac](https://github.com/jejjohnson/geobench/commit/cafecacf98233684d359256973497fbd595616a7))
* **reports:** add the sea on both sides of baja california, tutorial 7.1 ([#126](https://github.com/jejjohnson/geobench/issues/126)) ([fa0c254](https://github.com/jejjohnson/geobench/commit/fa0c25422b907dc0a07816265f5da5bb987d742a))
* **reports:** add the silent buoy heard by an island seismometer, for tutorial 10.6 ([#158](https://github.com/jejjohnson/geobench/issues/158)) ([98d085a](https://github.com/jejjohnson/geobench/commit/98d085a9c9db6c0f7d362a149ee7262708c5bb15))
* **reports:** add the speed of a glacier, for tutorial 10.4 ([#154](https://github.com/jejjohnson/geobench/issues/154)) ([3d71908](https://github.com/jejjohnson/geobench/commit/3d719085f5ae601190fc1267c0d497a592ae37e3))
* **reports:** add the tide and the tsunamis of gp tutorial 6.1 ([#118](https://github.com/jejjohnson/geobench/issues/118)) ([bbcde46](https://github.com/jejjohnson/geobench/commit/bbcde462bf1f31ebaa63c7873edfd270a12e074b))
* **reports:** add the wind burst, speeds without a direction as gaussian sites ([#163](https://github.com/jejjohnson/geobench/issues/163)) ([c442637](https://github.com/jejjohnson/geobench/commit/c4426374f885e468ccbb84ecd433c184f8a96eee))
* **reports:** add the winter birds, newton and laplace on 268 seabird surveys ([#165](https://github.com/jejjohnson/geobench/issues/165)) ([6eca427](https://github.com/jejjohnson/geobench/commit/6eca4279ab2ef523fbe2244f0a9fa1f7d7fda8fb))
* **reports:** add twenty years of CO2 from ships, tutorial 8.1 ([#134](https://github.com/jejjohnson/geobench/issues/134)) ([e06ca13](https://github.com/jejjohnson/geobench/commit/e06ca1321f48e3d045f86ea0b28689fd3b2f6104))
* **reports:** draw the gp figures as light png and interactive html ([#91](https://github.com/jejjohnson/geobench/issues/91)) ([4b2213d](https://github.com/jejjohnson/geobench/commit/4b2213d2ddd2f77dadaa703fee19a796bc03de89))
* **reports:** name the alarms of the seafloor recorders ([#135](https://github.com/jejjohnson/geobench/issues/135)) ([b9915d4](https://github.com/jejjohnson/geobench/commit/b9915d499c6b9c905702734b31f71da76646ba85))
* **reports:** sample the warm layer under the arctic ice with decoupled samples ([#153](https://github.com/jejjohnson/geobench/issues/153)) ([0ffe141](https://github.com/jejjohnson/geobench/commit/0ffe1415ed6ae8cf3203d1c743eea7c57ef4e7f5))
* **reports:** stop a solver early and count the missing work, on an atlantic storm ([#129](https://github.com/jejjohnson/geobench/issues/129)) ([ecf77ed](https://github.com/jejjohnson/geobench/commit/ecf77ed679677d7229a7a1eff8dbea9592d2f1d0))
* **reports:** the salinity of the baltic sea on triangles, tutorial 9.2 ([#143](https://github.com/jejjohnson/geobench/issues/143)) ([da33933](https://github.com/jejjohnson/geobench/commit/da33933304928fed108c0099d4184b8cdd14f75a))
* **reports:** the water without oxygen from a few neighbours, tutorial 9.3 ([#149](https://github.com/jejjohnson/geobench/issues/149)) ([b702d7e](https://github.com/jejjohnson/geobench/commit/b702d7e5fb4643a91dc555057abe9fa6d31ebbdb))
* **reports:** track the data, fits and figures of the page on every unknown ([#99](https://github.com/jejjohnson/geobench/issues/99)) ([0475e1b](https://github.com/jejjohnson/geobench/commit/0475e1b19f92461e7d9f9c421641909dfa6d3864))
* **reports:** track the data, fits and figures of the page on many functions ([#103](https://github.com/jejjohnson/geobench/issues/103)) ([7c33423](https://github.com/jejjohnson/geobench/commit/7c33423770a5f8bac07cbe2803ba4305ec449044))
* **reports:** track the data, fits and figures of the three approximations ([#95](https://github.com/jejjohnson/geobench/issues/95)) ([53c5e9a](https://github.com/jejjohnson/geobench/commit/53c5e9a16f5188b6cdc43a32310e2889abfe05ae))
* **reports:** track the data, fits and figures of the tutorial on a full grid ([#104](https://github.com/jejjohnson/geobench/issues/104)) ([63e122e](https://github.com/jejjohnson/geobench/commit/63e122efc2f581e4eaab92b318c5102d90931f14))
* **reports:** track the data, fits and figures of the tutorial on space × time ([#111](https://github.com/jejjohnson/geobench/issues/111)) ([dd31717](https://github.com/jejjohnson/geobench/commit/dd317176fa08badb561d0bf5068dc7941a5a9830))
* **reports:** track the data, fits and figures of the tutorial on trend, season and space ([#107](https://github.com/jejjohnson/geobench/issues/107)) ([7ff6a89](https://github.com/jejjohnson/geobench/commit/7ff6a89435ca9bfbf29893d249d6eb5bb6237704))
* **reports:** track the data, fits and figures of tutorial 3.2 on linear observations ([#106](https://github.com/jejjohnson/geobench/issues/106)) ([b9ca5bb](https://github.com/jejjohnson/geobench/commit/b9ca5bbc2d211c9a899968786fa0f771a0b3f91a))
* **reports:** track the figures and fits of the four gp tutorial pages ([#92](https://github.com/jejjohnson/geobench/issues/92)) ([71ad67f](https://github.com/jejjohnson/geobench/commit/71ad67f6dc70a000dd7538cddfd88445bf31cbcc))
* **reports:** track the gp reports' data with dvc on azure ([#88](https://github.com/jejjohnson/geobench/issues/88)) ([739c235](https://github.com/jejjohnson/geobench/commit/739c235005d48c0f63938ce6263af7ffc806a7f3))
* **reports:** track the introduction's data, fits and figures of the GP tutorials ([#94](https://github.com/jejjohnson/geobench/issues/94)) ([1197f82](https://github.com/jejjohnson/geobench/commit/1197f825ac31ccd02da19a5ded8f2ca7c9255d89))
* say which benches fit a budget of time and memory ([#78](https://github.com/jejjohnson/geobench/issues/78)) ([d3eefbb](https://github.com/jejjohnson/geobench/commit/d3eefbb70e0914fab677074195f6ce43b3702ea1))
* **scores:** score saved forecasts in a stage of their own ([#86](https://github.com/jejjohnson/geobench/issues/86)) ([95627df](https://github.com/jejjohnson/geobench/commit/95627dfb913af7d8b4cb1d0263e12185cc816db3))


### Bug Fixes

* **mapping:** give the altimeter download a command that finds the package ([#161](https://github.com/jejjohnson/geobench/issues/161)) ([cc90f7c](https://github.com/jejjohnson/geobench/commit/cc90f7c6d8e508a0b6b1e14079f8699a3ae00d98))
* put the swapped days and months of the spanish stations right ([#90](https://github.com/jejjohnson/geobench/issues/90)) ([f14a2f1](https://github.com/jejjohnson/geobench/commit/f14a2f1f53f8c123a71b61c15a6f7c113ac88382))
* **reports:** correct the poisson fit and the packed latitudes of the red tide report ([#162](https://github.com/jejjohnson/geobench/issues/162)) ([357f72d](https://github.com/jejjohnson/geobench/commit/357f72d898321df3edcb791083ad1b40b730c16f))


### Performance Improvements

* **tests:** run whole-scenario tests on main, not on pull requests ([#58](https://github.com/jejjohnson/geobench/issues/58)) ([f39cd00](https://github.com/jejjohnson/geobench/commit/f39cd0035a5290d0c5895384a59259cb09d78a47))


### Documentation

* **agents:** match the agent instructions to the bench and load the detailed rules by path ([#68](https://github.com/jejjohnson/geobench/issues/68)) ([41c2299](https://github.com/jejjohnson/geobench/commit/41c2299235ed223f07e9c1d0ecee4fa2a984361a))
* describe the bench where the template's text was left ([#69](https://github.com/jejjohnson/geobench/issues/69)) ([cc71719](https://github.com/jejjohnson/geobench/commit/cc717192c260145d452de1d6e1e5d12c31a7e40f))
* link the shared system map from the README and the landing page ([#66](https://github.com/jejjohnson/geobench/issues/66)) ([75bad8f](https://github.com/jejjohnson/geobench/commit/75bad8f6432f0ceebc777117ad89de01a007dcbc))
* replace the last of the template's notebook and references ([#72](https://github.com/jejjohnson/geobench/issues/72)) ([c51d59f](https://github.com/jejjohnson/geobench/commit/c51d59fc492e33f02599bab0e2caccfdf5fd89c9))
* **reports:** time the map of all ships with pyrox ([#136](https://github.com/jejjohnson/geobench/issues/136)) ([013e0b4](https://github.com/jejjohnson/geobench/commit/013e0b4e2f4953b25d1a92b8f660cee1fa0ac789))
* **toy:** add the toy test protocol, its candidates and three walkthroughs ([#75](https://github.com/jejjohnson/geobench/issues/75)) ([093ea92](https://github.com/jejjohnson/geobench/commit/093ea929e4fd7250575d818da0e165920e65f517))

## [0.0.2](https://github.com/jejjohnson/geobench/compare/geobench-v0.0.1...geobench-v0.0.2) (2026-12-14)


### Features

* add the knowledge-base bench with one dvc stage per scenario ([8967d6b](https://github.com/jejjohnson/geobench/commit/8967d6bc1b60698f8f2e60f5ed20f2a47da29fb8))
* add the knowledge-base bench with one dvc stage per scenario ([#13](https://github.com/jejjohnson/geobench/issues/13)) ([8967d6b](https://github.com/jejjohnson/geobench/commit/8967d6bc1b60698f8f2e60f5ed20f2a47da29fb8))
* **kb:** attribution scenario on draws from a known GEV ([#36](https://github.com/jejjohnson/geobench/issues/36)) ([74b102b](https://github.com/jejjohnson/geobench/commit/74b102ba9c846f663104d144d678526213a9ccfc))
* **kb:** bench the currents, the cloud gaps and the sea level forecast ([#35](https://github.com/jejjohnson/geobench/issues/35)) ([97dca6f](https://github.com/jejjohnson/geobench/commit/97dca6faf1daef17c0d499fbd6387288747255a6))
* **kb:** bench the detection curve, the detector comparison and the year's emissions ([#34](https://github.com/jejjohnson/geobench/issues/34)) ([318011c](https://github.com/jejjohnson/geobench/commit/318011cd2a86899148cf3583994887268d4df645))
* **kb:** time a second batch of fifteen strategies ([#28](https://github.com/jejjohnson/geobench/issues/28)) ([2ed92bc](https://github.com/jejjohnson/geobench/commit/2ed92bc27b8e2fd77a44ee0d539a62d902f5f89f))
* **kb:** time the cost batches in rounds, beside the machine's rate ([#30](https://github.com/jejjohnson/geobench/issues/30)) ([fbe63de](https://github.com/jejjohnson/geobench/commit/fbe63de6a83fc1e4b6c785756516a526f9223723))
* **kb:** time the strategies whose cost claims decide a clause ([#26](https://github.com/jejjohnson/geobench/issues/26)) ([8ccbeac](https://github.com/jejjohnson/geobench/commit/8ccbeac1476f962e60a57520debfad13a17e1551))
* **kb:** time the SVD at five sizes ([#27](https://github.com/jejjohnson/geobench/issues/27)) ([c16202a](https://github.com/jejjohnson/geobench/commit/c16202af10cfb8da9a3747d2b31be113f105f1df))
* **kb:** time the third batch, and the library strategies in their own environment ([#31](https://github.com/jejjohnson/geobench/issues/31)) ([02fc27a](https://github.com/jejjohnson/geobench/commit/02fc27a6f82de31ddc205952a52ae38f86533eb4))
* run the scenarios with the GeoStack backend as a dvc stage ([cbe325d](https://github.com/jejjohnson/geobench/commit/cbe325d158d565d4b1c5b98bc2bc419ee3086f3a))
* run the scenarios with the GeoStack backend as a dvc stage ([236f6d2](https://github.com/jejjohnson/geobench/commit/236f6d2ba7c9f067c03b36aa2879996c1d766bb0))
* run the scenarios with the GeoStack backend as a dvc stage ([7700848](https://github.com/jejjohnson/geobench/commit/7700848697884eb59ae6e01bcea5e38ad2a6f254))
* run the scenarios with the GeoStack backend as a dvc stage ([#17](https://github.com/jejjohnson/geobench/issues/17)) ([236f6d2](https://github.com/jejjohnson/geobench/commit/236f6d2ba7c9f067c03b36aa2879996c1d766bb0))
* run the scenarios with the GeoStack backend as a dvc stage ([#18](https://github.com/jejjohnson/geobench/issues/18)) ([cbe325d](https://github.com/jejjohnson/geobench/commit/cbe325d158d565d4b1c5b98bc2bc419ee3086f3a))
* write the bench's results through one dvc stage per scenario ([#11](https://github.com/jejjohnson/geobench/issues/11)) ([9898b42](https://github.com/jejjohnson/geobench/commit/9898b42cec6c5cd652fd891162968874e9deaf5f))


### Bug Fixes

* address the review comments left on merged pull requests ([#50](https://github.com/jejjohnson/geobench/issues/50)) ([5e5541c](https://github.com/jejjohnson/geobench/commit/5e5541c675475db265b1db5b39b2d62b5e70ef57))
* **docs:** lock a mystmd that the book theme supports ([#14](https://github.com/jejjohnson/geobench/issues/14)) ([b3014c1](https://github.com/jejjohnson/geobench/commit/b3014c1fcbafbb67c4d825383dda4fb660fea7fc))
* move the geostack pin to b66c287 and follow its declared selection ([#21](https://github.com/jejjohnson/geobench/issues/21)) ([0e28210](https://github.com/jejjohnson/geobench/commit/0e282102fc2540d63b8dc486cb3daa50a2d20807))


### Documentation

* **design:** propose where bench results live ([27222eb](https://github.com/jejjohnson/geobench/commit/27222eb43d7c153fe9c488416c7f11f035101e03))
* **design:** say what geobench is and how it is organised ([#23](https://github.com/jejjohnson/geobench/issues/23)) ([ea9f0bb](https://github.com/jejjohnson/geobench/commit/ea9f0bb1f7a1e93d5de390d67e8124db13a143fa))
* **github:** templates, review guidelines and stack-aware CI from research_template ([#7](https://github.com/jejjohnson/geobench/issues/7)) ([b801720](https://github.com/jejjohnson/geobench/commit/b801720413fcd8ec5e1a00d62037117068814744))
* merge dev into main (bench boundary) ([8cfa062](https://github.com/jejjohnson/geobench/commit/8cfa062d2086c8543e5c75d439ab89e9886b5fa6))
* rewrite the readme around one scenario, with a logo and an overview figure ([#37](https://github.com/jejjohnson/geobench/issues/37)) ([8c4bb2d](https://github.com/jejjohnson/geobench/commit/8c4bb2da8946157b7ccf7e2dd12abbea17879f03))
* state the bench's boundary with the knowledge base ([#19](https://github.com/jejjohnson/geobench/issues/19)) ([b41efad](https://github.com/jejjohnson/geobench/commit/b41efadd6366aa3f627ce2ed7b01f1da7a867082))
* write the results page's tables from the metrics files ([#12](https://github.com/jejjohnson/geobench/issues/12)) ([aa6b556](https://github.com/jejjohnson/geobench/commit/aa6b5564e046a6f66fc7d32e7369cc563c1e532b))

## Changelog
