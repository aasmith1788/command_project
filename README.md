# Pitcher Command from Inferred Intent

Purpose of project is to estimate a probability distibution over where 
he was trying to throw it. Fit in PyMC and SciPy on one season (2024) of 
pitch-level TrackMan rows. 
 
It is a three-stage hierarchical model. Each stage removes one aspect of a
pitch's location (1:what the league does with
that pitch shape in that count, 2: how that particular hitter gets worked, 3: pitcher effect). 
The last stage splits what remains into intent and miss, with per-pitcher effects
pooled toward similar pitchers.
 
Code layout, environment setup and how to run the scripts are in
[CODE_DOCUMENTATION.md](CODE_DOCUMENTATION.md).
 
---
 
## Model: Architecture and Decisions
 
```
Stage 1   y[i]      ~ StudentT(nu, mu_pop[i], sigma_pop[i])               NUTS
          mu_pop    = alpha + f_move(HB, IVB) + f_velo(velo) + u_tps + u_tc
          log sigma_pop = s0 + g_move(HB, IVB) + s_type + s_count + s_matchup
 
Stage 2   r1[i]     = y[i] - mu_pop[i]                                    NUTS
          r1[i]     ~ StudentT(nu, omega[b(i)], sigma_pop[i])
          omega[b]  = eta[g(b)] + omega_raw[b] * tau       non-centered
          eta[g]    = eta_raw[g] * tau_bin                 non-centered
 
Stage 3   r2[i]     = r1[i] - omega[b(i)]                                 penalized MLE
          eta_c     = (g[group(c)] + eps_c) @ T'           81 knot logits
          w_c       = softmax(eta_c)                       the intent surface
          r2[i]     ~ sum_m w[c(i), m] * N2(knot_m, Sigma_i + bw^2 I)
 
          miss[i]   = sum_m p[i,m] * || r2[i] - knot_m ||
          Command+  = 100 - (avg_miss - mean) / sd * 10
```
 
The same thing in words. Every pitch's location is four things added together,
and the metric is the size of the last one:
 
```
where the pitch went  =  what the league does with this shape, in this count   mu_pop
                      +  how this particular hitter gets worked                omega
                      +  where THIS pitcher was trying to put it               intent
                      +  how far he missed                                     miss
```
 
Height and side are fit as two separate models through Stages 1 and 2, and
only rejoin in Stage 3, where the execution kernel is bivariate and carries a
plug-in height/side correlation. The pitch data is mirrored: plate
side, horizontal break and release side are all reflected for left-handed
pitchers, so the model sees `same`-handed and `opposite`-handed matchups rather
than four hand combinations. 

### `mu_pop`: the population location
 
Where the league puts this pitch shape in this count against this matchup. 
 
Stage 1 is fit on a stratified training sample. each
pitch type × matchup × count cell is capped at `STAGE1_CAP_PER_CELL` pitches. This helps with 
computation time. Additionally, counts with fewer than 200 pitches are
dropped. The fitted surface is then evaluated on every pitch. Location is
standardized before fitting and rescaled on output.
 
Movement enters as a joint 2-D spline surface over horizontal and induced
vertical break (56 basis columns), group-centered on pitch type, so the surface
carries only within-type movement structure and the categorical block carries
the type means. Without the centering, surface and type effect were a
near-redundant pair.
 
Release speed enters as an additive 1-D smooth, for the height model only,
fit orthogonal to the movement surface so the two cannot trade the same variance.
It is dropped from the side model. That is an empirical finding, not a
simplification: with the smooth in, the side fit came back at R-hat 1.50 and ESS
7 on `tau_velo` while every other parameter in the stage sat at 1.02 or below,
with chains splitting bimodally (0.08, 0.08, 4.40, and one wandering 0.006–5.95)
and the disagreement confined to the top three basis coefficients over a velocity
region holding 1,803 of 140,139 pitches. Once horizontal movement is in the
surface, release speed carries no independent information about aim side, so
the scale has nothing anchoring it. Height is the opposite case: speed governs
drop, the data pin the smooth, and all four chains agree on the coefficients to
three decimals.
 
The categorical block is `u_tps` (pitch type × matchup, 14 levels) and `u_tc`
(pitch type × count, 83 levels). There is no separate count main effect: pitch
type × count already spans count, and a main effect on top of it came back at
0.021 with an HDI touching zero and the worst mixing in the stage.
 
`sigma_pop` is its own log-linear submodel, not a constant: a 2-D spline over
movement plus pitch type, count and matchup effects. Execution spread genuinely
varies by pitch shape, type, count and matchup. We use this number in Stage 3 when 
constructing command +.
 
Stage 1 is non-centered throughout, and the coefficients passed downstream are 
the posterior mean of the joint product
`w_raw × tau`, computed by multiplying the two sample-by-sample across MCMC
draws and then averaging, rather than multiplying their separate posterior means. 
In the non-centered parameterization, `w_raw` is a unit-normal random variable
and `tau` is the group-level standard deviation, so their product `w_raw × tau`
recovers the actual group effect coefficient.
Non-centering makes `w_raw` and `tau` anti-correlated in the posterior, draws
where `tau` is small compensate with large `w_raw` values and vice versa, so
the product of their individual means systematically misestimates the true
expected coefficient. On the 2024 side fit this naive shortcut diverged from the
correct joint mean by up to 1.54 standard deviations.
 
### `omega`: the batter effect
 
Stage 2 estimates a batter-level aim adjustment: how much each batter's
intended contact point shifts the pitch's target relative to the population aim
from Stage 1.

Each batter cell is defined by the combination of batter identity, pitch type,
and matchup (the mirrored pitcher-hand x batter-stance pairing). So the same
batter has a separate adjustment for fastballs in same-hand matchups versus
sliders in opposite-hand matchups, because the zone a pitcher targets shifts
with all three.

These batter cells are partially pooled through a three-level hierarchy. At the
top is a global mean. Below that sit octile groups: batters are binned into
eight tiers by exit velocity within their batting stance (not pooled across
stances, because pooled octiles partly encoded handedness rather than quality),
crossed with pitch type and matchup, giving 124 octile-level groups with a
median of 44 batters each and no singletons. At the bottom sit the 5,018
individual batter cells. A batter cell with few pitches is not removed; it is
 shrunk heavily toward its octile group, which is itself shrunk toward the
global mean. Batters with fewer than 10 tracked batted balls cannot be placed in
an exit-velocity octile and instead fall into a separate sparse bin that shrinks
directly to the global mean.

The pooling target is crossed on the raw pitch type, so a sparse batter's
slider adjustment shrinks toward what comparable hitters see on sliders
specifically.

Both the octile-to-global and batter-to-octile levels use a non-centered
parameterization (the same `w_raw x tau` structure described above). The
realized spread of batter adjustments is 0.048 ft for height and 0.053 ft for
side: small but real, roughly two-thirds the magnitude of the population
movement surface from Stage 1.
 
### the intent surface: where he was trying to throw
 
Stage 3 models each pitcher's intent distribution: given the pitch that arrived
at the plate, where was the pitcher trying to throw it?

Each pitcher x pitch type x matchup cell gets its own continuous aiming surface,
represented as a mixture of 81 Gaussian bumps arranged on a 9x9 grid with
0.30 ft spacing. The mixture weights come from a softmax so they sum to exactly
1. The grid lives in residual space, meaning it is centered on each pitch's base
location (population aim from Stage 1 plus the batter adjustment from Stage 2),
not fixed to the strike zone. The bumps are basis centers that define the shape
of the surface, not discrete zones or aim targets. The surface can be evaluated
at any continuous coordinate; nothing is binned.

The 81 knot logits are not free parameters. They are generated from a low-rank
basis matrix T, built from the eigenvectors of a second-order difference penalty
across the grid. The constant and linear eigenvectors are left unpenalized, so a
surface's overall position and tilt are unconstrained, while progressively
wigglier directions are shrunk and the roughest are truncated entirely. Placing
an i.i.d. Gaussian penalty on the coefficients in this basis is mathematically
equivalent to a smoothness penalty on the resulting surface.

Execution noise is folded in analytically rather than simulated. The observed 
pitch location is the intended location plus a bivariate Gaussian error using
the per-pitch population sigma from Stage 1 and a fixed height/side correlation.
Because both the intent mixture components and the execution error are Gaussian,
their covariances simply add: p(y) = sum_m w_m * N2(y | knot_m, Sigma_intent +
bandwidth^2 * I). This means the integral over the plate never requires
numerical approximation. The entire (N x 81) kernel matrix is constant across
optimizer iterations, and the full likelihood reduces to a gather operation plus
a logsumexp.

Pooling is a single level: each pitcher cell shrinks toward a group defined by
fastball-velocity octile x pitch type x matchup, giving 124 groups with a median
of 30 pitcher cells each. Cells with fewer than 30 pitches carry no free
deviation from their group surface; they are fully shrunk to the group mean.
1,309 of 3,850 cells clear that threshold, covering 82.2% of pitches. The group
coefficients and cell deviations share a single penalty strength lambda.
Pitchers with fewer than 25 fastballs or sinkers cannot be placed in a velocity
octile and are pooled into a separate sparse group that shrinks to global.

No pitcher or cell is pruned before fitting: all 496 pitchers and every cell
enter Stage 3. The only exclusion is the 300-pitch leaderboard gate applied
after fitting. Sparse cells are simply shrunk hard toward their group.

Stage 3 is fit by penalized maximum likelihood using L-BFGS with an exact
analytic gradient, not by MCMC. Nothing downstream reads the parameter
posterior; the output is the per-pitch intent distribution p(x | y), derived
from the fitted surface. Sampling the 28,660 parameters to characterize a
posterior that nothing consumes projected out to roughly 23 hours. The optimizer
converges in 82 iterations and 1 minute 53 seconds. The tradeoff is that
credible intervals on the surfaces themselves are unavailable, though the model
is unchanged and could be sampled if they were ever needed.
 
### `miss` and Command+
 
Miss is an expectation over the intent posterior, not a distance to a point:
 
```
miss[i] = integral || y[i] - x || p(x | y[i]) dx  =  sum_m p[i,m] * || y[i] - knot_m ||
```
 
`p(x | y[i])` is the cell's surface reweighted by where pitch `i` actually
landed. A pitch that lands on a region the surface supports is read as aimed
there and charged a small miss; a pitch nothing in the surface explains falls
back toward the cell's overall shape and is charged more. The metric is
therefore partly shaped by how concentrated each cell's surface is.
 
An earlier version scored each pitch against two fitted targets using prior
weights, which charged every pitch the distance to targets it was not going
for. A pitch landing perfectly on the primary target still scored
`(1-w) × separation`, that floor spanned 0.297 ft of a 0.390 ft total range,
and target separation alone explained R² = 0.47 of average miss.
 
Two versions are reported. `Command_Plus_Raw` uses raw feet; `Command_Plus_Adj`
divides by the per-pitch execution ellipse first, so a pitcher is measured
against the spread his pitch shapes actually carry. Both are scaled so 100 is
league average and 10 points is one standard deviation, with lower miss scoring
higher. The leaderboard is sorted on `Command_Plus_Adj`. Leaderboard
qualification is 300 scored pitches.
 
---
 
## Priors
 
The Stage 1 and 2 priors are empirically determined: each scale is computed
from the data rather than set by hand. Stage 3 has no priors in the Bayesian
sense; its penalty plays that role and is selected on held-out pitches.
 
| Prior on | What it measures | How it's computed |
|---|---|---|
| `tau_move`, `tau_velo` | how much aim varies across the movement plane | calibrated on the function, not the coefficients: an i.i.d. prior over the basis gives a surface with pointwise SD ≈ `tau × basis_scale`, so the rate is divided by that scale |
| `tau_tps`, `tau_tc` | spread of the categorical aim effects | carried forward from the per-cluster cell priors they replace, so the surface believes in the same amount of structure the cells did |
| `tau` (Stage 2) | how far one batter's effect sits from its octile | Exponential rate = 1 / (1.5 × between-batter SD of the Stage 1 residual), using only batter cells with ≥ 20 pitches so thin cells' execution noise does not inflate it |
| `tau_bin` (Stage 2) | how far one exit-velo octile sits from global | the same estimator applied to the spread of octile means. It comes out far smaller, so the prior is correspondingly tighter |
| `nu` | tail weight of execution error | sampled in Stage 1, then fixed in Stage 2. Stage 3's likelihood is Gaussian, so `nu` does not enter it |
| height/side correlation | tilt of the miss ellipse | fixed plug-in from Stage 2 residuals per (velo octile × pitch type × matchup), shrunk toward 0 by `n / (n + 50)` |
| `lambda` (Stage 3) | how hard to penalize surface wiggliness | selected from {1, 10, 50, 200} on a held-out 10% of pitches, then refit on all pitches |
 
The 2024 fit derives:
 
| Prior on | height | side |
|---|---|---|
| `tau` (Stage 2), implied prior mean | 0.279 ft | 0.284 ft |
| `tau_bin` (Stage 2), implied prior mean | 0.112 ft | 0.135 ft |
| movement surface rate | 0.83 | 0.62 |
| velo smooth rate | 0.85 | not fitted |
 
Stage 3's smoothing penalty is chosen rather than assumed, and the grid is
reported in full below.
 
---
 
## Validation Design
 
One season, so there is no walk-forward. Everything below is 2024, and the
only out-of-sample number in the pipeline is Stage 3's held-out 10% of pitches
(13,489 held out against 121,406 trained), used both to select `lambda` and to
score the intent surface against a uniform one.
 
That split is a random 10% of pitches. The same pitchers and cells appear on
both sides of it, so it tests how well a cell's surface predicts that pitcher's
other pitches. It does not test generalization to new pitchers, new games or a new season.
 
Three structural facts limit what the diagnostics can tell you.
 
The stages pass point estimates, not distributions. Stage 2 consumes Stage
1's fitted `mu_pop` as a fixed offset; Stage 3 consumes both. A stage cannot hand
a distribution forward (there is no way to subtract a bimodal `mu_pop`), which
is exactly why the intent mixture lives in Stage 3 and nowhere else. The
consequence is that a downstream stage converges cleanly even when an upstream
number is wrong: it simply absorbs the error into `omega` or into intent. Clean
Stage 2 and Stage 3 diagnostics are evidence about Stage 2 and Stage 3 geometry,
and are not a vote of confidence in the numbers they condition on.
 
Mirroring assumes perfect left/right symmetry. A left-handed batter facing a
righty and a right-handed batter facing a lefty are the same cell. If there is a
real asymmetry that is not a platoon effect (an asymmetrically called zone, say),
the frame cannot represent it, and it will be absorbed as pitcher deviation.
That assumption has not been tested.
 
Stage 3 treats execution error as Gaussian. Stage 1 fits it as Student-t, and
`sigma_pop` is that distribution's scale, not its standard deviation; at the
fitted `nu` of roughly 20 the true SD is about 5% larger. Stage 3 uses
`sigma_pop` directly as the Gaussian SD and does not model heavy tails.
 
There is no external validation. Nothing here is scored against outcomes.
Command+ has not been checked for year-over-year stability, for correlation with
walk rate or contact quality, or against any independent measure of command. The
model is internally coherent and its held-out likelihood beats the null, and that
is the whole of the current evidence.
 
---
 
## Results
 
The 2024 pipeline runs in 5h 52m: Stage 1 at 2,000 draws × 4 chains after 2,000
tuning steps (5h 35m), Stage 2 at 1,000 × 4 after 1,000 (15m 17s), Stage 3 by
optimization (1m 53s).
 
### Sampler health
 
| Stage | Dim | Divergences | Max R-hat | Min ESS | Verdict |
|---|---|---|---|---|---|
| 1 | height | 0 | 1.0071 | 1,097 | clean |
| 1 | side | 0 | 1.0069 | 849 | clean |
| 2 | height | 0 | 1.0000 | 1,533 | clean |
| 2 | side | 0 | 1.0000 | 1,259 | clean |
| 3 | joint | n/a | n/a | n/a | L-BFGS, converged in 82 iterations |
 
R-hat is the unrounded maximum over the monitored scale parameters (`alpha`,
`nu` and the `tau`s in Stage 1; `tau` in Stage 2). The run log prints these as
`1.0100` and flags them, which is an artifact: `az.summary` rounds to two
decimals before the comparison against the 1.01 threshold, so a true 1.0071 is
tested as 1.01 and fails a strict inequality. The fits are converged.
 
That table is the second attempt. The first, with the velo smooth in the side
model, produced 43 divergences, R-hat 1.50 and ESS 7 in Stage 1 side, and both
downstream stages still reported zero divergences and R-hat 1.00. Removing the
term fixed it, and doubling Stage 1's draws from 1,000 took height from 1.02 to
1.007.
 
### Posterior scales
 
| Parameter | height | side | what it is |
|---|---|---|---|
| `tau_move` | 0.389 | 0.454 | movement surface amplitude |
| `tau_velo` | 0.681 | not fitted | velo smooth amplitude |
| `tau_tps` | 0.246 | 0.403 | spread across type × matchup |
| `tau_tc` | 0.146 | 0.080 | spread across type × count |
| `nu` | 20.3 | 24.3 | execution tail weight |
| `tau` (Stage 2) | 0.104 | 0.110 | between-batter |
| `tau_bin` (Stage 2) | 0.024 | 0.012 | between exit-velo octile |
 
`tau_bin` sitting at a fifth of `tau` in height and a tenth in side is the
octile rung doing its job and no more: batters differ, exit-velo octiles differ
much less, and the model says so rather than being told.
 
### Is there real signal in each effect
 
Every row in feet, so the four are directly comparable against each other:
 
| effect | height | side | the span it covers |
|---|---|---|---|
| population location, `mu_pop` | 0.074 | 0.055 | SD of the fitted surface across all pitch shapes |
| batter effect, `omega` | 0.048 | 0.053 | SD across 5,018 batter cells |
| intent spread within a cell | 0.269 | 0.217 | implied SD of where he aims, given the fitted surface |
| execution error, `sigma_pop` | 0.900 | 0.834 | SD of the miss around that intent |
 
None collapses, so each is finding variation the others do not explain. The
ordering is the substantive result: execution error is three to four times the
intent spread, and more than an order of magnitude larger than either the
population or the batter term. Most of where a pitch ends up is missing, not
choosing. That is the premise the metric depends on, and it is measured here
rather than assumed.
 
The side surface being narrower than the height surface (0.055 vs 0.074) is
also the right ordering physically, and it was backwards before the velo fix, at
0.184 with a spurious +1.81 ft tail.
 
### Does the fitted intent surface beat no surface at all
 
Held-out log-likelihood per pitch on 13,489 pitches, against a uniform intent
surface (equal weight on all 81 knots), the null that says a pitcher has no
location preference within a pitch type beyond his base location:
 
| `lambda` | train ll/pitch | held-out ll/pitch |
|---|---|---|
| 1.0 | −2.5307 | −2.5449 |
| 10.0 | −2.5804 | −2.5881 |
| 50.0 | −2.6395 | −2.6449 |
| 200.0 | −2.6978 | −2.7018 |
| uniform | n/a | −2.7482 |
 
+0.2033 nats per pitch over the null, out of sample. Train and held-out track
each other closely at every penalty level (0.014 nats apart at the selected one),
so the surface is not overfitting the 82.2% of pitches whose cells are free to
move. The selected `lambda` is the smallest value on the grid, so a weaker
penalty was never tried and may do better still. The uniform surface is a weak
null; the gain shows the surfaces carry structure, not that they are the best
available description of intent.
 
Two supporting numbers. Mean surface entropy is 3.21 nats against 4.39 for
uniform over 81 knots, so the fitted surfaces are genuinely concentrated. And the
within-cell SD of the per-pitch posterior is 0.0052. That is small, but the point is
that it is not zero: the previous version's intent map ignored the individual
pitch entirely, and this one conditions on it.
 
### What Command+ looks like
 
173 of 496 pitchers clear the 300-pitch bar. Mean 100.0 by construction, SD
10.03, range 74.5 to 126.7.
 
| Pitcher | Team | n | avg miss (std) | aim spread | Command+ |
|---|---|---|---|---|---|
| Crooks, Dylan | OKL_SOO | 301 | 1.047 | 0.426 | 126.7 |
| Aschenbeck, Evan | TEX_AGG | 778 | 1.055 | 0.405 | 125.3 |
| Rustad, Carter | MIZ_TIG | 688 | 1.073 | 0.402 | 121.8 |
| Connell, Kirby | TEN_VOL | 367 | 1.092 | 0.437 | 118.3 |
| Carlson, Parker | AUB_TIG | 309 | 1.098 | 0.431 | 117.0 |
 
Command+ in this table is `Command_Plus_Adj`.
 
---
 
## Why a Distribution Over Intent
 
A single fitted target per pitcher forces a claim the data does not support:
that a pitcher throwing a slider to a righty in a 2-1 count has one place he
wants it, and then charges him for every foot he sits away from a target he
may not have been going for.
 
Carrying the full surface instead means the model can report how much it knows,
and that varies substantially across the population:
 
| | Tolle, Payton | Veach, Chris |
|---|---|---|
| Command+ | 109.7 | 85.6 |
| avg miss (std) | 1.137 | 1.266 |
| Aim spread | 0.372 ft | 0.513 ft |
| Pitches | 1,151 | 334 |
 
`aim_spread` is the SD of the intent posterior in feet: how tightly the model
can place where he was aiming on a given pitch. Across the leaderboard it runs
0.372 to 0.524, a 41% spread. It is reported beside the metric rather than
folded into it, deliberately: it is an honesty measure, not a correction.
 
It is not purely a sample-size story. A wide `aim_spread` also means a genuinely
diffuse intent surface. A pitcher who spreads the ball around has a flatter
density and the model is correspondingly less sure which knot any single pitch
was headed for. Both readings are useful and the number does not distinguish
them, which is worth knowing before leaning on it.
 
---
 
## Example: Hagen Smith
 
Arkansas, left-handed, 1,054 pitches, Command+ 99.9 (88th of 173), almost exactly
league average. The metric alone says nothing about how he pitches. The intent
surfaces do.
 
Each panel is one pitcher × pitch type × matchup cell, rendered on a
continuous mesh. Top row is the same-handed matchup, bottom is cross-handed.
Averaged over every count; each pitch carries its own base location, so this is a
genuine marginal over counts rather than a fit to pooled data. Red is the shared
peak density, white is zero.
 
![Hagen Smith intended zone, 2024](output/figures/intent_zone_hagen_smith_2024.png)
 
```
Fastball   SAME  n=161            peak 2.75 ft, +0.06
Fastball   CROSS n=383            peak 2.75 ft, −0.45
Slider     SAME  n=153            peak 2.05 ft, +0.46
Slider     CROSS n=196            peak 1.88 ft, −0.02
Splitter   SAME  n=  2  [pooled]  Splitter CROSS n= 67   peak 1.96 ft, −0.89
ChangeUp   SAME  n=  1  [pooled]  ChangeUp CROSS n= 41   peak 2.17 ft, −0.89
Cutter     SAME  n= 17  [pooled]  Cutter   CROSS n= 19   [pooled]
Sinker     SAME  n=  1  [pooled]  Sinker   CROSS n= 13   [pooled]
```
 
A clean two-tier plan. The fastball sits at 2.75 ft in both matchups, holding the
top of the zone. The slider lives at 1.9–2.1 ft, working off the bottom. Against
righties the splitter and changeup share essentially one location (1.96/−0.89
and 2.17/−0.89), which is what you would want if they are meant to tunnel.
 
He works away from both hands: +0.30 ft against lefties, −0.37 against righties.
The axis convention is not assumed. It is fixed empirically from hit-by-pitch
locations across the full season, where left-handed batters are struck at −1.84
(n=430) and right-handed batters at +1.85 (n=558).
 
Panels labelled `pooled` fall below the 30-pitch threshold, so they carry no
free deviation and show their group's surface; that label is the model's own
behavior, not a plotting heuristic. He threw 2 splitters, 1 changeup and 1 sinker
to left-handed hitters all season. Those panels are the shape of a league
splitter-to-a-lefty, positioned by one or two pitches. They are worth reading as such,
not as a target he has. The n=13–19 pooled cells are on much firmer ground:
enough pitches to place the surface, not enough to earn their own shape.
 
That distinction (drawing every fitted cell, and saying plainly which ones are
his and which are borrowed) is what the pooling was built for. It is the reason
nothing is dropped for having a thin sample.
 
---
 
Claude Code was used to assist with coding.
 
