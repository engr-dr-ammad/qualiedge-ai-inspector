# Research protocol, draft 0.4 (not frozen)

**Title:** Checking the Checker: Cost-Constrained Drift Monitoring and Human Review for Reliable Industrial Visual Inspection
**Author:** Ammad Aslam, QualiEdge AI
**Status:** proposed protocol. No confirmatory results. Items marked *(fix before freeze)* are settled on development and calibration data only. The frozen version will be dated and archived on Zenodo before any held-out evaluation.
**Application focus:** automotive and general industrial manufacturing.

All earlier feasibility results are kept in this folder (`feasibility_run1_log.txt`, `feasibility_run2_log.txt`). The change log at the end covers every draft.

## 1. Objective

Find out when an automated visual-inspection system can no longer be trusted to make operational decisions, and whether label-free drift monitoring combined with finite human capacity improves overall outcomes. Outcomes are counted separately:

- defective parts released (escapes);
- good parts permanently rejected (false rejections);
- held parts;
- human inspections;
- production delay.

The detector stays frozen.

## 2. Hypotheses

These are hypotheses, not expected findings. Negative and mixed results are reported.

**Negative finding kept from run 2.** With a fixed threshold, none of the 156 category–shift combinations reduced recall: shifts either had no material effect or raised false rejections. This result stays in the paper.

- **H1a, false rejection (fixed threshold).** Under shifts classed as *false-reject-inducing*, P3 gives a lower final false-rejection rate than P1 and P4, at an equal or capped hold rate, under the same human capacity.
- **H1b, escape after operational re-tuning (revised hypothesis, developed during feasibility after run 2).** When the reject threshold is re-tuned after a shift by a pre-specified rule (Section 5), the re-tune can release defects that the original threshold would have caught. P3 then gives a lower escape rate than P1 and P4 under the same human capacity. A fixed-threshold control is always reported alongside. We make no claim about how often factories re-tune thresholds this way.
- **H2, harmless changes (non-inferiority).** Under shifts classed as *no material effect*, P3 is non-inferior to P1:
  - the upper 95% confidence bound of the difference in final false-rejection rate is below **1 percentage point**;
  - the upper bound of the difference in review-plus-hold rate is below **2 percentage points**.

  *Why these margins (set without looking at policy results):*
  - 1 pp equals the design false-rejection rate at t_rej, so P3 may not double the nominal false-rejection rate on a harmless change;
  - 2 pp is one part in a 50-part window, the smallest change a line supervisor would notice, and one fifth of the 10% review budget.
- **H3, operational feasibility.** Latency and workload limits on named edge hardware. **Untested until such hardware is available.**

## 3. Data

- Amazon VisA, all 12 categories, archive `VisA_20220922.tar` (CC BY 4.0), SHA-256 `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`.
- Split at the original-image level, seed 20261128, per category:
  - normals: 60% memory / 10% calibration / 10% development / 20% held-out;
  - defects: 30% development / 70% held-out.
  - The manifest lists every image with its SHA-256.
- **Held-out images are not loaded before freeze.**
- Streams are synthetic sequences from held-out images at 5% defect prevalence, drawn without replacement, with onset at 30% of the stream and 200 replicates per category and condition.

## 4. Preprocessing, resolution and detector

- **Preprocessing:**
  - aspect-preserving resize of the long side to 256 or 384 px, then grey padding to a square;
  - shifts are applied before padding;
  - padding patches are excluded from the memory bank, the scores and the global descriptor.
- **Detector:** PatchCore-style, WideResNet-50-2 ImageNet weights, layer-2 and layer-3 features, random projection to 384 dimensions, random 10% memory subsample, image score = maximum patch distance.
- **Resolution choice rule** (fixed before run 3, independent of policy outcomes):
  - use 384 px if, averaged over all 12 categories, it improves clean development recall at t_rej or small-defect recall by **≥ 0.05**, without raising the clean M3 false-alarm probability at 5% prevalence;
  - otherwise use 256 px.
  - Time per image and memory are reported for both. Small defects are the lowest tercile of mask-area share within each category.
- **Thresholds:** t_rej is the 99th percentile of clean calibration normal scores.

## 5. Scenarios, policies and capacity

**Threshold scenarios:**
- **Fixed (control):** t_rej throughout.
- **Re-tune:** 10 parts after onset, the threshold is set to t′ = max(t_rej, 99th percentile of the *calibration* normals with the same shift applied). Calibration images are never evaluation images. For the S5 ramp, the re-tune uses the first ramp level.

**Shared human capacity, the same for every policy.** Total inspections ≤ B × stream length, with B = 10% (primary) and 5% and 20% as sensitivity analyses. At most 2 × B × 50 inspections in any 50 consecutive parts. Live reviews and reinspections of held parts draw on this one pool.

**Policies:**
- **P1 static:** review band below the threshold in force, sized for review use B on clean calibration data.
- **P2:** decisions identical to P1; reported for transparency.
- **P3 drift-triggered.** Outside a warning, a narrower band. During a warning, **contested** parts are escalated:
  - fixed scenario: contested = parts above the threshold (risk of false rejection);
  - re-tune scenario, after the re-tune: contested = parts between t_rej and t′ (risk of escape).
  - Contested parts are reviewed if capacity allows, otherwise **held**.
- **P4u uncertainty control:** a band around the threshold in force, sized for B, with no drift information.
- **P4r random control:** review each part with probability B.

**Hold and reset rules:**
- **Trigger:** an active monitor warning.
- **Queue:** first in, first out, limit 10 parts. When the queue is full, the automatic decision applies.
- **Reinspection:** at most one held part per step, from capacity left after live reviews. Accuracy equals the simulated reviewer's.
- **Final disposition:** every held part gets one. Parts still queued at the end of the stream are reinspected afterwards and counted as post-stream inspections, with their delay.
- **Delay:** measured in part-slots from hold to disposition.
- **Reset:** an M3/M4 warning clears after 3 consecutive windows whose standardised median has absolute value below 0.5, and the CUSUM then restarts. M1/M2 warnings latch, as a comparison.
- **Line-stop arm:** whether to add one is *(decided before freeze)*.

## 6. Shifts and defect evidence

- **Shift levels** are fixed at 256 px and scaled with resolution, and all are reported:
  - illumination ×0.55, 0.70, 0.85, 1.10, 1.25;
  - blur radius 0.5, 1.0, 1.5, 2.5 px;
  - alignment (2 px, 0.5°), (4, 1), (8, 2), (16, 3);
  - S5 blur ramp.
- **Effect classes** use thresholds of 0.10, at t_rej (fixed) and at t′ (re-tuned).
- **Contrast-based defect evidence:** |mean(defect) − mean(ring)| / (std(ring) + 1) on grey levels. The ring is the mask dilated by 5 px at 256 (scaled with resolution), minus the mask. Report the median ratio after/before the shift, for all defects and for small defects.
  - *Validation:* the measure should stay near 1 under brightness changes that do not hide defects, apart from clipping, and should fall under blur mainly for small defects.
  - Masks are used only for this offline check, never as monitor inputs.

## 7. Monitors and false-alarm targets

| Monitor | Input | Statistic |
|---|---|---|
| M1 | global layer-3 descriptor distance, per image | one-sided CUSUM, k = 0.5 |
| M2 | log detector score, per image | two-sided CUSUM, k = 0.5 |
| M3 | median of M1's input over non-overlapping windows of 10 parts | one-sided CUSUM, k = 0.5 |
| M4 | median of M2's input over windows of 10 | two-sided CUSUM, k = 0.5 |

**Calibration.** h is the smallest grid value with a bootstrapped stream-level false-alarm probability ≤ 5% on clean calibration normals at the category's stream length.

**The 5% target, defined precisely.** The probability of at least one false alarm in a clean development stream of the category's length with 5% randomly placed defects is ≤ 5%. Reported for every monitor:
1. stream-level false-alarm probability at 0%, 1%, 5%, 10% and 20% defect prevalence, with random and clustered defect placement;
2. false alarms per 1,000 parts (CUSUM restarts after each alarm);
3. share of windows of 10 parts containing an alarm;
4. detection rate and delay after a genuine shift onset.

**Primary monitor for P3** (rule fixed before run 3): the monitor that meets the 5% target at 5% random prevalence in the most categories. Ties go to the shorter median detection delay over shifts classed as false-reject-inducing.

## 8. Simulated reviewers

Three settings, all of them assumptions:
- perfect (optimistic sensitivity case);
- sensitivity 0.90 / specificity 0.95;
- sensitivity 0.75 / specificity 0.90.

## 9. Outcomes and cost

- **Counts:** N_E escapes, N_R permanent false rejections, N_H holds, N_I inspections (live, reinspection and post-stream), T_D total delay in part-slots, maximum queue length.
- **Primary outcomes, tested separately:** false-rejection rate (H1a), escape rate (H1b) and hold rate (reported with both).
- **Cost (secondary):** C = c_E·N_E + c_R·N_R + c_H·N_H + c_I·N_I + c_D·T_D.
  - c_H covers handling and storage only, since inspection and delay are costed separately.
  - The costs are **hypothetical**. Results are shown over a grid fixed now:

| Unit cost | Values |
|---|---|
| c_E | 20, 100, 500 |
| c_R | 5, 10, 20 |
| c_H | 0.5, 2, 5 |
| c_I | 1, 3 |
| c_D | 0, 0.01, 0.05 per part-slot |

  - For each grid cell, report which policy has the lowest cost and by how much. No single cost ratio is chosen as representative.

## 10. Analysis

- Paired streams (same images, order, onset, seeds) for all policies and scenarios.
- 95% bootstrap confidence intervals, resampling source images within categories.
- Category-level results next to aggregates.
- **All 12 categories in the main analysis.** The secondary analysis covers development AUROC ≥ 0.85; capsules and macaroni2 were weak in runs 1 and 2.
- No held-out labels are used for any choice.

## 11. Reproducibility and hardware

- **Pinned components:** packages, weights, dataset hash, manifest, stream generator, simulator.
- **Where it runs:** one GitHub Actions job per category.
- **Where results go:** JSON is printed to the job logs in chunks and also stored as artifacts.
- **Timing caveat:** runner timings are not edge timings.

## 12. Prior work

Unchanged from draft 0.3. The two items reported by the reviewer still need the author's own confirmation before citation.

## 13. Scope and limits

- The study does not claim:
  - IATF 16949 compliance;
  - use at any company;
  - validation with real operators;
  - medical-device suitability;
  - that factories commonly re-tune thresholds after nuisance rejects.
- Conclusions are limited to VisA, the synthetic shifts, the simulated reviewers and the hardware used.

## 14. Freeze checklist

1. Whole-image preprocessing — done in run 2; resolution chosen by the rule in Section 4 after run 3.
2. Monitor false-alarm target met by the primary monitor, with all four metrics reported.
3. All 12 categories retained; weak categories identified.
4. Shift levels fixed and all reported; contrast-based evidence measure validated.
5. Escapes, false rejections, holds, inspections and delay reported separately.
6. Hold queue, reinspection, final disposition and reset rules implemented and checked.
7. H2 margins and the cost grid fixed (this draft); line-stop decision made.
8. No held-out image used.

## Change log

**Draft 0.1** (reviewer): original pre-registration.

**Draft 0.2** (after literature check): decision bands written out, P4 controls, H2 added, prevalence fixed, MVTec AD excluded, prior-work status table.

**Draft 0.3** (after feasibility run 1):
- whole-image preprocessing replaces centre cropping;
- 13 graded shift levels;
- defect-mask evidence check;
- P3 may review or hold parts above t_rej;
- false warnings counted over the full stream;
- M2 added;
- all 12 categories kept;
- H1 split into H1a and H1b;
- H3 added.

**Draft 0.4** (after feasibility run 2):
1. H1b is redefined as escape after a pre-specified operational re-tune. A fixed-threshold control is added, and the run 2 negative finding is kept.
2. Holds become an explicit queue: shared finite capacity, reinspection accuracy, delay, a queue limit, and final disposition of every held part.
3. Cost model with a fixed hypothetical grid, with no double counting.
4. Window-median monitors M3 and M4 are added. The 5% target is defined precisely; the robustness grid covers defect prevalence and clustering, plus three additional false-alarm metrics.
5. 256 vs 384 px comparison with a pre-set choice rule.
6. The Laplacian-based evidence check is replaced by a contrast-based measure with a validation rule.
7. H2 margins are set and justified.
8. Reset and hold rules are written out.
9. Rule for choosing the primary monitor.
