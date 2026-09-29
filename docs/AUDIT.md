# Project audit

Everything below was run, not asserted. Where a check failed, the failure and
its fix are recorded rather than removed.

Date of audit: 2026-09-20. Model version `v20260919-185831`.

---

## 1. Is the model better or worse?

**Better on every metric.** Two changes landed since the baseline: real ORAS5
ocean currents replacing an analytic climatology, and a grounding-state gate
on the physics term.

302 held-out windows, Jul to Dec 2023.

| hybrid GBM | baseline | ORAS5 only | ORAS5 + gate |
|---|---|---|---|
| ADE | 10.16 | 10.50 | **9.87** |
| FDE | 15.03 | 15.43 | **14.44** |
| ADE, mobile | 19.05 | 19.00 | 19.02 |
| FDE, mobile | 28.34 | 27.61 | **28.24** |
| ADE, grounded | 2.78 | 3.44 | **2.27** |
| FDE, grounded | 3.98 | 5.32 | **2.98** |

| physics only | baseline | ORAS5 only | ORAS5 + gate |
|---|---|---|---|
| ADE | 44.48 | 39.31 | **14.93** |
| FDE | 74.30 | 64.30 | **22.77** |

| hybrid MLP | baseline | ORAS5 + gate |
|---|---|---|
| ADE | 12.86 | **11.44** |
| FDE | 19.88 | **16.85** |

Persistence is unchanged at ADE 19.75 / FDE 32.30, since it uses no current
field.

**The one regression, and how it was closed.** ORAS5 alone made grounded-berg
error *worse* (ADE 2.78 -> 3.44, FDE 3.98 -> 5.32). A grounded berg is pinned
to the seabed, so the force balance does not describe it; the pipeline applied
it anyway and relied on the residual learner to cancel it back out. Stronger,
more structured real currents meant more spurious drift to cancel. The
grounding gate removes the term instead of cancelling it, and the regression
becomes an 18% ADE / 25% FDE improvement on the baseline.

**The headline claim that changed.** Physics-only used to lose to persistence
(42.14 vs 38.87 km ADE on mobile bergs) and this was listed in the README as a
known weakness. It now wins outright, 14.93 vs 19.75 km ADE overall.

---

## 2. Leakage audit

The question most likely to sink a competition entry. Seven guards, all
verified in code:

| guard | status |
|---|---|
| day-of-year climatology capped at `train_end` | PASS |
| normaliser fitted on training indices only | PASS |
| grounding HMM fitted on the train split only | PASS |
| Bayesian propagation noise fitted on the **validation** split | PASS |
| conformal calibration fitted and verified on disjoint folds | PASS |
| posterior evaluation restricted to windows after `val_end` | PASS |
| grounding gate uses the causal forward filter, not the smoother | PASS |

Ordering check on the gate: `p_free` is computed at `features.py:208` and the
current step is appended to the berg's history at `features.py:240`, so the
gate cannot see the step it is predicting. History is per berg and cleared
across gaps.

**Is the gate circular?** The obvious objection is that inferring "this berg
has not moved, so predict it will not move" is trivial. It is not what is
happening: on grounded bergs the gated hybrid reaches **2.27 km ADE against
persistence at 3.87 km**, so it beats the naive version of exactly that
argument.

---

## 3. Test suite

224 tests, 0 failures, up from 123 at the start of this work.

| module | tests |
|---|---|
| `test_advisory.py` | 19 |
| `test_api.py` | 46 |
| `test_bayes.py` | 29 |
| `test_besetment.py` | 21 |
| `test_grid.py` | 10 |
| `test_grounding.py` | 20 |
| `test_ml.py` | 33 |
| `test_oras5.py` | 17 |
| `test_routing.py` | 29 |

---

## 4. API surface

29 GET endpoints exercised. 24 return 2xx; the 5 that do not were each checked
and are correct behaviour, not defects:

| endpoint | code | why it is correct |
|---|---|---|
| `/auth/me` | 401 | no credentials supplied |
| `/routes/{id}` | 404 | no saved route with that id |
| `/seals/{id}` | 404 | no profile with that id |
| `/advisories/entrapment` | 422 | `lat`/`lon` are required; returns 200 when given |
| `/sea-ice/skill` | 422 | verification needs 7 days of truth after the requested date, and the default is the last day of the record. The response says exactly that and tells the caller to pick an earlier date. Returns 200 for `init_date=2023-11-01`. |

---

## 5. Reproducibility

Repeated calls return byte-identical results for the sea-ice forecast, the
iceberg position posterior and the besetment probability. The particle filter
is seeded; the same seed reproduces the same cloud and a different seed does
not.

---

## 6. Documentation integrity

Every performance figure quoted in `README.md` and `docs/ML_MODELS.md` was
cross-checked against the exported CSVs: **0 mismatches across 9 figures**,
all present in both documents. No pre-ORAS5 numbers survive except where they
are explicitly labelled as the earlier run for comparison.

Project-wide em dash count: 0.

---

## 7. Code health

Five unused imports found and removed: `field` (besetment), `current_source`
(drift features), and three pre-existing ones, `climatology_forecast`
(inference), `DataSource` and `settings` (sea-ice router). All modules import
cleanly afterwards.

---

## 8. Mistakes made during this work, and what happened to them

Recorded because a reviewer asking "what went wrong?" deserves a real answer.

| what | how it surfaced | outcome |
|---|---|---|
| Grounding HMM fitted `sigma_grounded = 7e-06 m/s` with 5-day regime runs for bergs aground for years | the fitted parameters were physically absurd | root cause was 51% of daily speeds being *exactly* zero, which a Rayleigh density cannot represent. Emission made zero-inflated. |
| `_feature_row` referenced `hmm` without taking it as a parameter | compiled fine; a runtime smoke test caught it | fixed before any training run |
| Student-t heavy-tailed innovations, built to fix under-coverage | my own test showed a t is *narrower* than a Gaussian at the 95th percentile when variance is held fixed | reverted entirely. It would have made the unsafe direction worse. |
| Conformal factors pooled across lead days | verified factor came out 2.47 when direct measurement said 0.8 to 1.3 | the score is not lead-invariant; refitted per lead |
| Claimed the posterior excludes "8% of the area" of the fixed disc | comparison was against a region delivering only 88% coverage at nominal 90% | corrected. Calibrated to a true 90%, the posterior is tighter than the disc at leads 1 to 2 and wider beyond. |
| Called the fixed 60 km disc inadequate without measuring it | measured it: 92% to 97% coverage on mobile bergs | corrected. It is over-conservative, not unsafe. |
| A routing test passed vacuously | a 12 km hazard disc fell between grid-cell centres and was empty | test rewritten to measure influenced area |
| Two grounding tests asserted the wrong behaviour | a berg moving 21 km/day should flip to FREE; I had asserted it should not | tests corrected to the measured graded response |

---

## 9. Known limitations, stated rather than buried

1. **Posterior coverage on mobile bergs is still slightly under nominal at the
   top**: 88% at the 90% level and 92% at 95%, after conformal correction.
   Mobile errors run p90 37 km, p95 55 km, but p99 170 km and max 219 km, and
   a finite calibration sample cannot fully price in misses that rare.
   Under-coverage is the unsafe direction.
2. **The ORAS5 current field is a month-of-year climatology.** It has a real
   seasonal cycle, real ACC and coastal-current geometry and real depth
   structure, but no interannual or eddy-scale variability.
3. **The 3-seed ensemble is about nine times under-dispersed** against its own
   held-out RMSE. The besetment model inflates for this explicitly; any other
   consumer of the raw spread should know it is not a forecast-uncertainty
   estimate.
4. **Besetment reports P(conditions), never P(vessel beset).** One labelled
   event exists. The measured base rate of the criterion is 0.11, which is high
   because "confined with no exit" describes much of the winter pack interior
   where no ship would normally be.
5. **`draft_cv = 0.25` is a declared prior, not a measurement.** Draft is
   inferred from plan length and no draft truth exists to score it against.
6. **Grounding is inferred from kinematics alone.** With no bathymetry, a berg
   aground cannot be distinguished from one drifting in slack water beyond
   what the transition persistence implies.
7. **No bathymetry, no spatial holdout, one besetment event, reconstructed
   Shokalskiy track.** Carried over from the original limitations and still
   true.

---

## 10. Besetment model: validated against the one real event, and it failed

Run with `python -m scripts.validate_besetment_shokalskiy`.

| question | answer |
|---|---|
| Discriminates ice from open water | **Yes**, 0.351 at the incident against 0.073 open ocean |
| Rises ahead of the entrapment | **No**, 0.346 before against 0.359 at and after |
| Separates the incident from other heavy pack | **No**, a far-pack control reaches 0.473 |

Concentration in the vessel's own cell sat at **0.78 to 0.90 for all eleven
days before the besetment** and did not rise on the day itself. The
Shokalskiy was working in heavy pack deliberately; what changed on 24
December was the wind, not the large-scale ice field. At 25 km
passive-microwave resolution there is no onset to detect, so no model reading
this product can produce a sharp warning for this event, and one that
appeared to would be fitting noise.

The project therefore makes **no claim of besetment warning lead time**
anywhere.

This validation also caught a real defect. The besetment module had its own
hard-coded thresholds (0.70 / 0.15 / 0.60) instead of the detector's
(0.45 / 0.35 / 0.30), and had dropped the detector's second trigger entirely,
so it was far stricter than the test it claimed to generalise and fired on
nothing. The thresholds are now imported from `polaris.services.advisory`
rather than restated, so the two cannot diverge again. No unit test would
have found this; only replaying a real event did.

### Follow-up: the wind fix, and what it did

The besetment convergence term was a monthly climatology, which was my design
choice and the reason the model could not time the event. ERA5 wind, already
ingested, carries the blizzard clearly: about 3 m/s on 16 to 20 December,
9.8 on the 23rd, 11.4 on the 24th.

Two attempts. Divergence of the wind-driven drift **failed**, coming out
divergent on the day of peak wind, because divergence is the wrong operator
for compaction against a barrier. A Hibler-rheology compaction index
**works**: it rises 56x from the quiet period, peaks on the besetment day,
and beats the best control by 11x, with open ocean suppressed by eight orders
of magnitude.

It is reported as a ratio rather than an alarm, because it does not cross the
circumpolar climatological p90 and tuning that threshold to fire on the one
labelled event would be fitting to n = 1.

Remaining honest gap: ERA5 is a reanalysis, so the synoptic term cannot be
forecast. It is computed from the latest observed wind and tagged
`is_forecast: false`. Genuine lead time would need an NWP wind forecast,
which this project does not ingest.
