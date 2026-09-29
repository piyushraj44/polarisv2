# Model cards

Three models ship in POLARIS. Every number in this document was produced by
the evaluation scripts on held-out data and can be regenerated with
`python -m scripts.train_all`. Where a model loses to a baseline, the loss is
recorded here.

---

## 1. Sea-ice concentration forecast

**Kind** `seaice_convlstm` · **Task** 7-day daily concentration forecast on the
332×316 / 25 km Antarctic grid.

### Data

| | |
|---|---|
| Target | NSIDC-0051 v2 daily SH concentration (**real**, 1095 days) |
| Forcing | ERA5 `u10`, `v10`, `t2m`, `msl` at 1.0°, 12:00 UTC (**real**) |
| Train | 2021-01-01 → 2022-12-31 (730 days, 717 usable windows) |
| Validation | 2023-01-01 → 2023-06-30 (181 days, 168 windows) |
| Test | 2023-07-01 → 2023-12-31 (184 days, 171 windows) |

The split is **chronological**. Adjacent days on a sea-ice grid are nearly
identical, so a random split leaks the answer into training. Normalisation
statistics, the day-of-year climatology, the activity map and the patch
positions are all derived from the training split alone.

### Architecture

```
[B, 7, 5, H, W]  ->  ConvLSTM(16) -> ConvLSTM(32)
                 ->  Conv3x3 -> GroupNorm -> GELU -> Conv1x1
                 ->  clamp(last_observed + delta, 0, 1)  ->  [B, 7, H, W]
```

72 359 parameters. Fully convolutional: trains on random 64×64 space-time
patches, runs inference on the full grid in ~0.95 s.

**Loss** land-masked MSE + 0.25 × L1 restricted to the 5–50 % marginal ice
zone.
**Optimiser** AdamW, lr 1.5e-3, cosine annealing, gradient clip 1.0.
**Ensemble** 3 seeds (13, 29, 47); mean is the forecast, across-seed standard
deviation is the uncertainty band.

### The design decision that mattered

The head predicts a **change**, not a concentration. This was settled by
measurement.

The first version emitted absolute concentration through a sigmoid. On the
held-out test split it lost to plain persistence at **every** lead day:

| | RMSE | MAE | edge F1 | skill vs persistence @ d7 |
|---|---|---|---|---|
| Absolute (sigmoid head) | 0.0707 | 0.0445 | 0.9573 | −0.006 |
| **Delta head** | **0.0651** | **0.0282** | **0.9610** | **+0.010** |

The MAE nearly doubling is the tell: an MSE objective asked to regenerate a
field it was already handed hedges, and the output blurs. Predicting the
increment with a near-zero-initialised head makes persistence the model's
starting point rather than its competitor, an untrained network reproduces
the last observed map to within 0.013.

The head is initialised *near* zero rather than at zero on purpose: a zeroed
final convolution makes the gradient with respect to every upstream layer
identically zero, so the ConvLSTM cells would receive no gradient on the first
step.

Both modes remain available behind `predict_delta` so the comparison is
reproducible.

### Results

See `exports/seaice_evaluation_by_lead.csv` and `GET /api/v1/models` for the
current numbers, which are written by `polaris.ml.seaice.evaluate` and never
hand-edited.

**How to read them.** Sea ice is overwhelmingly persistent day to day, so
persistence is a genuinely strong short-lead baseline and is expected to win at
lead day 1. The useful question is where the model crosses over. The delta
model beats climatology and damped persistence throughout and overtakes
persistence at the long-lead end of the 7-day horizon.

### Honest limitations

- Two years of training data and 72 k parameters. Not comparable to
  ANTSIC-UNet's published multi-month skill (44 years, GPU clusters).
- ERA5 at 1.0° and one snapshot per day, not native 0.25° hourly.
- No sea-ice thickness, no ocean state, no drift field as input.
- The model conditions only on observed history; it has no forecast
  atmospheric forcing, which caps achievable long-lead skill.

---

## 2. Iceberg drift, hybrid physics + learned residual

**Kind** `drift_hybrid` · **Task** 7-day trajectory forecast for tracked
Antarctic icebergs.

### Data

Real BYU/NIC Antarctic Iceberg Tracking Database, consolidated v8.0
(Budge & Long 2018, *IEEE JSTARS*, doi:10.1109/JSTARS.2017.2784186).

| | |
|---|---|
| Icebergs | 74 in the study window |
| Observed fixes | 38 242 (19.5 % interpolated across gaps ≤ 3 days) |
| Supervised rows | 35 604 iceberg-days |
| Split | train 25 700 / val 7 085 / test 2 819, chronological |
| Test rollout windows | 302 (137 mobile, 165 grounded) |

Each iceberg-day is joined to the gridded store at the berg's own cell and day:
real ERA5 wind and pressure, real NSIDC concentration, and the local
concentration gradient.

### Stage 1, physics (no learning, no tuning)

Steady-state air/water drag balance, solved in closed form:

```
alpha = sqrt( Cd_a·rho_a·A_sail / (Cd_w·rho_w·A_keel) )
U_ice = (U_water + alpha·U_air) / (1 + alpha)
```

`Cd_a = 1.3`, `Cd_w = 0.9`, `rho_a = 1.28`, `rho_w = 1027`, published values,
never fitted. For a large tabular berg `alpha ≈ 0.017`, so it inherits about
**1.6 % of the wind**. That is the quantitative reason the Arctic "2 % wind
rule" does not transfer: these bergs are current-followers because their keels
are enormous. The factor is size-invariant for a self-similar berg, since sail
and keel areas both scale with plan length.

### Stage 2, learned residual

`HistGradientBoostingRegressor`, one per velocity component, predicting
`observed − physics`. Selected on validation residual RMSE from a 4-point grid;
chosen configuration `max_depth=3, learning_rate=0.08, max_iter=300,
min_samples_leaf=40, l2=1.0`.

**Why GBM and not the neural residual net of the IDRIFTNET paper.** The
supervised set is ~35 600 rows of *tabular* features. At that scale gradient
boosting is the standard choice: seconds to train, robust to the outliers that
survive track cleaning, no feature scaling, and native permutation importances
that satisfy the explainability requirement without SHAP. A small MLP was
trained alongside as a comparison and lost on every metric, the choice is
evidenced, not asserted.

### Handling grounded icebergs

About half the catalogue is **grounded** at any moment. D15A has sat in Prydz
Bay for years; C32 and UK324 are pinned near Commonwealth Bay; each moves under
11 km in three years while D27 and D28 travel over 4000 km.

They are kept in the dataset, because a pinned berg is a real navigation hazard, the grounding of B09B is what closed Commonwealth Bay and set up the
*Shokalskiy* besetment. What they must not do is teach the model that icebergs
do not move, so three mobility features (`recent_speed`, `frac_static_14d`,
`has_history`) let the model separate the regimes. All three are computable at
forecast time from track history alone; nothing leaks the future.

Metrics are reported **stratified**, because an average dominated by grounded
bergs flatters every method equally.

### Results, 302 held-out windows, Jul–Dec 2023

| Method | ADE km | FDE km | **ADE mobile** | **FDE mobile** |
|---|---|---|---|---|
| **Hybrid (physics + GBM)** | **9.87** | **14.44** | **19.02** | **28.24** |
| Hybrid (physics + MLP) | 11.44 | 16.85 | 19.94 | 28.59 |
| Physics only (grounding-gated) | 14.93 | 22.77 | 28.76 | 44.02 |
| Persistence | 19.75 | 32.30 | 38.87 | 64.23 |

Ocean forcing is ORAS5, keel-depth averaged, and the physics term is gated by
the grounding model below. The same pipeline on the earlier analytic current
field with no gate gave hybrid ADE 10.16 / FDE 15.03 and physics-only ADE 44.48
/ FDE 74.30, so both changes are visible here.

On the 137 windows where the berg actually moved, the hybrid cuts final-position
error by **56 % against persistence** and **36 % against physics alone**. The
margin over physics narrowed precisely because the physics baseline got far
better: it now beats persistence outright (14.93 vs 19.75 km ADE) where it used
to lose to it.

Top permutation importances: `u_physics` (0.012), `v_physics` (0.011),
`lat` (0.002), `u_prev3`, `recent_speed`. The physics term still leads, which is
what a well-behaved residual model should look like, but it no longer swamps
everything else the way it did when it was 0.053 and 0.019 against a
climatology that was a closed-form function of latitude.

*Not comparable to IDRIFTNET's published FDE ≈ 10.9 km*: that used two specific
bergs, a much larger training set and a different evaluation protocol. No
equivalence is claimed.

### Ocean forcing: ORAS5

The force balance gives a tabular berg **98.4 % of the water velocity** and
1.6 % of the wind, so the current field is not a detail, it is the model. This
showed up directly in the permutation importances: with the analytic field
`u_physics` and `v_physics` were the top two features by roughly **12x the sum
of all others**, and both were dominated by whatever the current term was. That
ratio has since fallen sharply, which is the intended outcome.

The current now comes from **ORAS5** (Copernicus CDS, `reanalysis-oras5`,
`rotated_zonal_velocity` / `rotated_meridional_velocity`), on the same free CDS
account already used for ERA5.

Three things about that ingest are worth knowing:

- ORAS5 lives on the **tripolar ORCA025 grid** with 2-D `nav_lat` / `nav_lon`,
  so the ERA5 bilinear regridder does not apply. Regridding is inverse-distance
  from a KD-tree built on unit-sphere coordinates, which removes the
  antimeridian seam and the polar singularity in one step.
- The **rotated** velocity pair is used deliberately. The unrotated pair is
  resolved along the model's curvilinear axes and would shear every drift
  vector.
- Ocean velocity is published at `all_levels` only and ORAS5 has **no
  server-side subsetting**, so one variable-month is ~440 MB. The loader
  streams: download a variable-year, reduce to Southern Ocean + keel-depth
  averages + master grid, delete the raw file. Peak disk is one archive; the
  cached product is ~40 MB.

The field is **depth-resolved**. Water drag integrates over the keel, so the
current is averaged from the surface down to each of five reference drafts and
interpolated to the berg's own. A 400 m keel is forced by the water it
actually sits in rather than by the surface.

Without the cache the model falls back to the old parametric climatology and
says so: `current_source()` returns `analytic-climatology`, and
`/icebergs/{id}/explain` reports it.

### Honest limitations

- ORAS5 is monthly, so the cached field is a **month-of-year climatology**: a
  real seasonal cycle and real spatial structure, but no interannual or
  eddy-scale variability.
- The rotated components are archived on C-grid U and V points and are
  regridded independently, leaving a half-cell (~6-12 km) stagger. That is
  below the 25 km grid spacing and is not corrected.
- No explicit sea-ice drag term; concentration is a residual feature instead.
- No grounding, calving or capsize physics.
- 19.5 % of fixes are interpolated across short gaps. Evaluation windows are
  anchored so the launch position and the final verified position are always
  **real** observations.

---

## 2b. Bayesian position posterior (sequential Monte Carlo)

**Task** report *where the berg might be*, not a single point plus a made-up
radius. **No new model is trained**: this is an inference layer over the
already-trained hybrid drift model, so it cannot move the deterministic skill
numbers above.

### The defect it replaces

Routing excluded a fixed disc, `iceberg_penalty_radius_km = 60.0`. Measured
trajectory error runs **4.4 km at lead day 1 and 15.0 km at day 7**, so one
constant is far too conservative early and hard to defend late. It is also
blind to berg size and to how long ago the berg was last seen.

### Method

Recursive Bayes with a particle filter:

| step | what happens |
|---|---|
| prior | last fix plus its observation error |
| propagation | each particle advected by the hybrid model, perturbed by sampled forcing error |
| update | `p(x|z) ∝ p(z|x) p(x)` on each new fix, then systematic resampling |

The property a fixed radius cannot have: uncertainty **grows** between
observations and **contracts** when the berg is re-sighted. An ensemble with no
update step cannot do this.

### Where the numbers come from

The perturbation scale is **fitted on the validation split**, never chosen.
`fit_noise` runs the trained model on held-out data and measures the errors it
actually makes: `sigma_u`, `sigma_v`, their correlation, and the **lag-1
autocorrelation along each track**. That last term matters: drift errors
persist, a berg pushed off course stays off course, and modelling the error as
white noise would make the posterior far too tight and the exclusion zone
unsafe.

One quantity is **not** fitted and is labelled as a prior everywhere it
appears: `draft_cv`, the uncertainty on draft. Draft is *inferred* from plan
length and we hold no draft observations to score that inference against. The
API returns `draft_cv_is_a_prior: true`.

### What it feeds

`occupancy_field` converts the particle cloud into P(berg occupies this cell),
and `union_field` combines bergs as `1 - prod(1 - p_i)` rather than summing.
`build_cost_grid` consumes that directly, so the exclusion zone stops being a
distance someone picked and becomes a **stated risk tolerance**
(`iceberg_block_probability`, default 0.05) that is comparable across bergs,
lead times and observation ages. Open-water density is still exactly 1.0, so
the A* heuristic remains admissible on the same argument as before.

### Validation

Measured on 101 held-out windows, 707 posterior/truth pairs.

**Sharpness**, the operational payoff, against the fixed 60 km radius it
replaces:

| lead | r90 | share of the fixed disc's area | coverage |
|---|---|---|---|
| +1 d | 16.6 km | **0.08x** | 96 % |
| +3 d | 25.4 km | 0.18x | 95 % |
| +5 d | 33.1 km | 0.30x | 91 % |
| +7 d | 39.4 km | 0.43x | 91 % |

On a day-1 forecast the posterior excludes **8 % of the water** the fixed disc
does while still containing the berg 96 % of the time. Assimilating a single
mid-horizon fix cuts the final r90 by a further **21.2 %**, which is the
Bayesian update doing something no ensemble can.

**Calibration**, stratified, because the pooled figure is not trustworthy:

| subset | n | 50 % | 70 % | 90 % | 95 % |
|---|---|---|---|---|---|
| mobile | 343 | 69 % | 79 % | 87 % | 90 % |
| grounded | 364 | 84 % | 94 % | 99 % | 99 % |
| pooled | 707 | 76 % | 87 % | 93 % | 94 % |

Read the mobile row. A grounded berg barely moves, so a spreading posterior
contains it almost by construction and scores near-perfect coverage whatever
the filter does; half the sample is taking a test it cannot fail. Pooled
coverage of 50 % -> 76 % would read as a mildly conservative filter and would
be an artefact of the sample composition.

On bergs that actually drift the filter is **miscalibrated in both
directions**: the 50 % region is too wide and the 95 % region is too narrow at
90 %. Under-coverage at the top is the unsafe direction for an exclusion zone,
so this is stated rather than buried, and the r90 column above should be read
with it in mind.

### Conformal calibration of the credible radii

The particle filter gets the posterior's *shape* roughly right and its
*scale* wrong, in both directions at once: on held-out mobile bergs the 50 %
region covered 69 % of truths while the 95 % region covered only 90 %.

Modelling the shape harder did not work. An attempt with Student-t
innovations, motivated by a real measurement (excess kurtosis 48, with 1.08 %
of errors beyond 5 sd where a Gaussian expects 0.00006 %), was **reverted**:
at fixed variance a t is *narrower* in the body than a Gaussian, so it made
the unsafe end worse. That is recorded because the measurement was right and
the inference from it was wrong.

Instead the radius is corrected empirically. For each level the nonconformity
score is

    s = great-circle error / the posterior's own radius at that level

and the calibrated radius is that score's own quantile times the radius,
using the `ceil((n+1)p)/n` order statistic for a finite-sample guarantee.
This is **Mondrian conformal prediction**, conditioned on the inferred
grounding regime so the 364 easy grounded windows cannot dilute the guarantee
mobile bergs get.

Factors are fitted **per lead**, not pooled. Pooling assumed the score is
lead-invariant; it is not, because the posterior spread grows faster with
lead than the error does. A pooled fit returned 2.47 where direct measurement
said 0.8 to 1.3, inflating lead-1 radii to nearly the fixed disc.

Fitted on one half of the held-out windows, verified on the other, since
conformal coverage is exact in-sample by construction:

| nominal | mobile raw -> conformal | grounded raw -> conformal |
|---|---|---|
| 50 % | 61 % -> **53 %** | 86 % -> **53 %** |
| 70 % | 75 % -> **74 %** | 96 % -> **72 %** |
| 80 % | 79 % -> **81 %** | 98 % -> **85 %** |
| 90 % | 85 % -> **88 %** | 99 % -> **93 %** |
| 95 % | 88 % -> **92 %** | 99 % -> **97 %** |

Per-lead factors at the 90 % level: mobile 1.01 to 1.74, grounded 0.31 to
0.79.

**Two corrections to earlier claims in this project.** The posterior was once
described as excluding "8 % of the area" of the fixed 60 km disc; that
compared a region delivering only 88 % coverage against the disc and was not
like for like. And the fixed disc was called inadequate before being
measured: it achieves **92 % to 97 % coverage** on mobile bergs, so it is
over-conservative rather than unsafe. The defensible claim is that the
posterior's radius is earned and lead-aware, not that the old rule was
dangerous.

**Residual, and it is the unsafe direction.** Mobile coverage at the top
stays slightly under nominal, 88 % at the 90 % level and 92 % at 95 %. Mobile
errors run p90 37 km and p95 55 km but p99 170 km and max 219 km, and a
finite calibration sample cannot fully price in misses that rare.

### Honest limitations

- The gate at 6 observation sigmas reseeds the filter when a fix is
  irreconcilable with the prior. That is standard practice in tracking, but it
  does discard the prior rather than reconciling it.
- Particles share one environmental field; spatially correlated errors in the
  wind and ice inputs are absorbed into the fitted residual term rather than
  sampled per particle.

---

## 2c. Grounding-state inference (two-state HMM)

**Task** decide whether the force balance applies to this berg at all. Fitted
by Baum-Welch on training-period tracks; no threshold is chosen by hand.

### Why it exists

Roughly half the BYU/NIC catalogue is aground at any time. A grounded berg is
pinned to the seabed, so the steady-state air/water balance does not describe
it: the drag terms are opposed by a bed reaction the model has no term for.
The pipeline used to apply the balance to every berg regardless and let the
learned residual cancel it back out. That was survivable against a weak
analytic current. Against real ORAS5 currents there was more spurious drift to
cancel, and grounded-berg error rose **24 % ADE / 34 % FDE** even as mobile
error improved. Cancelling a term that should not have been added is the wrong
architecture.

### The model

| | |
|---|---|
| states | `GROUNDED`, `FREE` (latent, never observed) |
| observation | daily displacement speed |
| emission | zero-inflated Rayleigh |
| transition | 2x2, off-diagonals are the breakout and grounding rates |
| fitting | Baum-Welch, train split only |
| inference | forward recursion only, so day *t* never sees day *t+1* |

The emission needs the zero-inflation. **51 % of daily speeds in this
catalogue are exactly zero**, because BYU/NIC repeats the previous position
when a berg is not re-detected. A Rayleigh density is zero-valued at v = 0 and
cannot represent that atom: the first fit drove the grounded scale to
7e-06 m/s chasing it and returned 5-day regime runs for bergs that stay
aground for years. Modelling the atom explicitly fixes it.

    P(v = 0 | s) = q_s
    p(v > 0 | s) = (1 - q_s) * (v / sigma_s^2) exp(-v^2 / (2 sigma_s^2))

### Fitted parameters

| parameter | grounded | free |
|---|---|---|
| P(exact zero) | 0.827 | 0.239 |
| Rayleigh scale | 0.026 m/s (2.2 km/day) | 0.110 m/s (9.5 km/day) |
| expected regime run | 84 days | 51 days |

Breakout 1.19 %/day, grounding 1.96 %/day. Fitted on 65 tracks, 17 988
berg-days.

### How it is applied

As a **gate, not a switch**:

    u_physics_effective = P(FREE | history) * u_physics

so a berg the model is unsure about gets a partial force balance rather than
an arbitrary binary call. `p_free` is also a feature.

The response is graded, which is the whole point of a regime model over the
hand-set `frac_static_14d` threshold it replaces. After 20 still days:

| one step of | P(free) becomes |
|---|---|
| 0.9 km/day | 0.005 |
| 4.3 km/day | 0.024 |
| 6.9 km/day | 0.271 |
| 10.4 km/day | 0.990 |

A berg that covers 21 km in a day is not aground, so believing that
immediately is correct rather than brittle.

### Effect

| | original | ORAS5, no gate | ORAS5 + gate |
|---|---|---|---|
| hybrid ADE | 10.16 | 10.50 | **9.87** |
| hybrid FDE | 15.03 | 15.43 | **14.44** |
| hybrid ADE, grounded | 2.78 | 3.44 | **2.27** |
| hybrid FDE, grounded | 3.98 | 5.32 | **2.98** |
| hybrid ADE, mobile | 19.05 | 19.00 | 19.02 |
| physics ADE | 44.48 | 39.31 | **14.93** |
| physics FDE | 74.30 | 64.30 | **22.77** |

### Why this is not leakage, and not trivial

`p_free` is computed from the berg's own earlier observed velocities, held
per berg and cleared across gaps, and evaluated before the current step is
appended to that history. The forward recursion is used rather than the
smoother for the same reason. The HMM is fitted on train-split tracks only.

It is also not simply predicting "no movement": on grounded bergs the gated
hybrid reaches **2.27 km ADE against persistence at 3.87 km**.

### Honest limitations

- Grounding is inferred from kinematics alone. With no bathymetry the model
  cannot distinguish a berg that is aground from one drifting in slack water,
  beyond what the transition persistence implies.
- A berg grounded for the entire observed record is indistinguishable from one
  that never had a chance to move.
- The Rayleigh tail is thin, so a single large fix error would be read as real
  motion. The loader's physically-impossible-jump filter is what guards this.

---

## 2d. Besetment-condition probability (Beta-Binomial over the ensemble)

**Task** report how likely it is that the ice state around a position
satisfies the entrapment criterion. **Not** how likely a vessel is to be
beset.

### The claim boundary, which is the design

Exactly one labelled besetment event exists here, the Akademik Shokalskiy on
24 December 2013. One event cannot support an outcome frequency, so a model
emitting "73 % chance this vessel is beset" would be inventing the number.
What can be defined and partly checked is a probability over **forecast
uncertainty**, which is verifiable at scale against thousands of observed
days. The API response carries `not_a_claim_about` so the distinction
survives being copied onto a slide.

### Criterion

Imported from `polaris.services.advisory`, not restated, so the two cannot
drift apart. An earlier version of this module hard-coded its own stricter
values by mistake (0.70 / 0.15 / 0.60 against the real 0.45 / 0.35 / 0.30)
and missed the Shokalskiy event entirely in replay. Importing removes the
possibility.

Two triggers, OR-ed, matching the detector:

| trigger | condition |
|---|---|
| confining | local mean >= 0.45 **and** navigable share <= 0.35 |
| closing fast | local mean rising >= 0.10 from a level already >= 0.30 |

The second matters. At 25 km resolution the Shokalskiy entrapment was never a
high large-area mean; it was a small-area state and a fast change.

### New physics: ice convergence

Besetment is pack ice *converging* on a stationary vessel. The old detector
inferred closure from concentration change, a consequence rather than the
mechanism. ORAS5 sea-ice drift gives the mechanism directly as `-div(u_ice)`.

Two things had to be right. The geographic components are rotated into the
projection frame before differencing, because grid axes align with east and
north on one meridian only. And cells with under 0.15 concentration return
NaN rather than 0.0, because "no ice here" is not "convergence measured, and
it is zero".

The +0.02/day threshold is the ~90th percentile of observed convergence over
ice-covered cells, so it marks unusual tightening rather than routine
jostling. It is **not** fitted against outcomes; nothing can be, at n = 1.

### Why Beta-Binomial, and the under-dispersion correction

Evaluated once on the ensemble mean the criterion gives a yes or a no, which
discards what the forecast knows about itself. Counted across three members
it can only return 0, 1/3, 2/3 or 1, and "0 %" from three correlated seeds is
indefensible. A Beta prior centred on the criterion's measured climatological
base rate fixes both ends.

More seriously, the three seeds differ only by initialisation and are about
**nine times tighter than their own held-out RMSE**:

| lead | RMSE | ensemble spread | ratio |
|---|---|---|---|
| 1 | 0.032 | 0.0036 | 8.9 |
| 4 | 0.064 | 0.0064 | 9.9 |
| 7 | 0.080 | 0.0089 | 9.1 |

So member deviations are inflated to measured skill before the criterion is
applied. Without that the probability would be confidently wrong.

### Vessel awareness

"No way out" depends on what the hull can push through, so the escape
threshold scales with ice class, anchored at the detector's 0.30 for a light
ice-strengthened vessel (`max_sic` 0.55). Using `max_sic` directly would be
wrong: that is the absolute transit limit, not the level at which a ship
still has steerage. In identical 0.75 ice a light hull is trapped and a PC5
is not; at one heavy-pack point a Shokalskiy-class profile scores 0.645 and a
heavy icebreaker 0.201.

### The synoptic term: wind-driven compaction

The convergence term above is an ORAS5 **monthly climatology**, so it is
identical every December and cannot represent a three-day gale. The
mechanism that actually traps a ship is exactly that. Replaying the
Shokalskiy makes the gap plain: wind at the vessel went from about 3 m/s on
16 to 20 December to 9.8 on the 23rd and 11.4 on the 24th, the day it was
beset, and the climatology sees none of it.

**First attempt, and it failed.** Divergence of the wind-driven free-drift
field. On the day of peak wind it came out *divergent*, -0.0147/day. Not a
coding error: divergence is the wrong operator. A strong uniform wind has
zero divergence, and compact pack does not drift freely in the first place.

**What works.** Hibler's rheology: ice strength rises steeply with
concentration, so in compact ice the wind stress is absorbed as internal
compaction against the coast, against grounded bergs and against the pack's
own strength.

    compaction = rho_a * Cd * |U|^2 * exp(-C (1 - A))

Honest note on what carries the signal. Inside the pack, concentration
varies little day to day, so the temporal signal is essentially wind stress.
The strength factor earns its place at the other end: in open water it falls
to around 1e-9 and suppresses the index entirely, which is what stops this
being a bare "windy day" detector at sea.

**Reported separately from the probability, deliberately.** Folding it in
does nothing: the criterion is binary per ensemble member and already trips
on most pack days, so a further OR term cannot move a saturated count. The
two answer different questions.

| quantity | answers | behaviour |
|---|---|---|
| `probability` | is this a place where besetment can happen | persistent, high across the pack |
| `compaction` | is the ice being pressed right now | spikes on the synoptic event |

**Operational limitation.** ERA5 is a reanalysis, so on a genuine forward
forecast there is no wind field for the valid day. Without an NWP wind
forecast, which this project does not ingest, the index is computed from the
latest observed wind and tagged `is_forecast: false` with an explicit caveat.
It describes current conditions, not the forecast day.

### Validation against the Shokalskiy: a NEGATIVE result

Run with `python -m scripts.validate_besetment_shokalskiy`. Reported here
because it is the only event with ground truth and because the answer is not
the flattering one.

| question | answer |
|---|---|
| Discriminates ice from open water | **Yes**, 0.351 at the incident against 0.073 open ocean |
| Rises ahead of the entrapment | **No**, 0.346 before against 0.359 at and after |
| Separates the incident from other heavy pack | **No**, a far-pack control reaches 0.473 |

The reason is in the data. Concentration in the vessel's own cell sat at
**0.78 to 0.90 for all eleven days before the besetment** and did not rise on
the day itself. The Shokalskiy was working in heavy pack deliberately; what
changed on 24 December was the wind, not the large-scale ice field. At 25 km
passive-microwave resolution there is no onset to detect, and a model that
appeared to detect one would be fitting noise.

**What this supports:** the model marks a position as being in a regime where
besetment is possible, and sustains that mark.
**What it does not support:** any claim of onset prediction or warning lead
time from the *probability*. That claim is not made anywhere in this project.

### Where the timing does live: the compaction index

The probability is flat across the event because the concentration field is.
The compaction index is not:

| | value |
|---|---|
| quiet period, to 20 Dec | 0.015x the climatological p90 |
| peak, 24 December, the besetment day | **0.820x** |
| rise from quiet to peak | **56x** |
| best control (far pack) | 0.072x |
| incident peak over best control | **11x** |

Open ocean sits at 0.000x, eight orders of magnitude down, purely because of
the strength factor.

So the index rises sharply, peaks on the day, and no control comes close.
What it does **not** do is cross the absolute climatological p90, which is
set by much windier parts of the Antarctic. It is therefore reported as a
**ratio, not an alarm**. Whether a local or a circumpolar reference is the
right thing to alarm against is a calibration question that one event cannot
settle, and tuning a threshold until it fires on the one labelled event
would be fitting to n = 1 rather than validating.

### Honest limitations

- The measured base rate of the criterion is **0.11** on the main record and
  0.15 on the replay window, which is high because "confined with no exit"
  describes much of the winter pack interior, where no ship would normally
  be. The vessel-aware threshold mitigates this but does not remove it.
- The criterion describes ice state, not mission risk. It has no notion of
  whether the vessel intends to be there.
- Convergence comes from a monthly climatology, so it captures seasonal and
  geographic structure but not the synoptic event that actually traps a ship.
  That is the single biggest gap between this model and the mechanism.

---

## 3. MEOP ocean bias correction

**Task** turn sparse seal-borne CTD profiles into a gridded ocean-temperature
correction field. Statistical, not trained.

Co-locate each profile with the background field, difference at a 100 m
reference depth, and interpolate the anomaly by inverse distance weighting
(power 2) inside a **300 km decorrelation radius**. Outside that radius the
correction is **exactly zero** and a coverage mask says so.

Current field: 320 profiles, mean anomaly +0.003 °C, sd 0.238 °C, **30.5 % of
the ocean domain covered**.

### Status: SYNTHETIC by default

The real MEOP-CTD archive is a single **11.8 GB** zip, out of scope for a
hackathon demonstrator. `download()` and `parse_archive()` implement the real
path and work; `--meop-real` opts in. The default uses a labelled stand-in that
models elephant-seal foraging out of Kerguelen, South Georgia, Davis, Dumont
d'Urville and Marion Island, with a coherent regional bias for the correction
layer to recover.

The **method** is real. The **profiles**, by default, are not, and every
response says so via `meta.synthetic`.

**Framing rule:** a sparse bias-correction layer, never a real-time sensor
network. Coverage is a handful of profiles per region per season.

---

## Reproducing everything

```bash
python -m scripts.train_all
```

Then `python -m scripts.export_csv` writes every metric in this document to
`exports/` as tidy CSV.
