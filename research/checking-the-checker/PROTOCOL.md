# Research protocol, draft 0.3 (not frozen)

**Title:** Checking the Checker: Cost-Constrained Drift Monitoring and Human Review for Reliable Industrial Visual Inspection
**Author:** Ammad Aslam, QualiEdge AI
**Status:** proposed protocol. No confirmatory results. Items marked *(fix before freeze)* are settled in feasibility on development and calibration data. The frozen version will be dated and archived on Zenodo before any held-out evaluation.
**Application focus:** automotive and general industrial manufacturing.

Draft history: 0.1 by the author's reviewer; 0.2 after the first literature check; 0.3 after feasibility run 1 (GitHub Actions run 46089531464). Changes are listed at the end.

## 1. Objective

Find out how an industrial visual-inspection system should respond when its automatic decisions may have become unreliable because imaging conditions changed. Specifically: whether label-free drift monitoring, combined with a fixed human-review capacity, reduces wrong final decisions. Wrong decisions are of two kinds, counted separately:

- a **defective part released** (escape);
- an **acceptable part rejected** (false rejection).

The detector stays frozen. The study is about the decision policy, not about retraining.

## 2. Hypotheses

These are hypotheses, not expected findings. Negative and mixed results will be reported.

- **H1a, false rejection.** Under shifts classed as *false-reject-inducing* (Section 6), a drift-triggered review policy (P3) produces a lower final false-rejection rate than P1 and P4 under the same review capacity.
- **H1b, escape.** Under shifts classed as *recall-reducing*, P3 produces a lower escape rate than P1 and P4 under the same review capacity.
- **H2, harmless changes.** Under shifts classed as *no material effect*, P3 does not increase review use, holds or false rejections relative to P1 beyond a margin *(fix before freeze)*.
- **H3, operational feasibility.** The full pipeline meets predefined latency and workload limits on named edge hardware. **H3 stays untested until such hardware is available.**

P3 trades false rejections for **holds** (parts quarantined because review capacity ran out). H1a is therefore always reported together with the hold rate and throughput, never on its own.

A weighted cost analysis is **secondary**. Unit costs are fixed before the held-out run, and results are shown for several cost ratios (escape : false rejection : hold : review).

## 3. Data

- Amazon VisA, all 12 categories, official archive `VisA_20220922.tar` (CC BY 4.0). SHA-256 of the archive used in run 1: `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362`.
- Split at the original-image level, seed 20261128, per category:
  - normals: 60% memory bank / 10% calibration / 10% development / 20% held-out evaluation;
  - defects: 30% development / 70% held-out evaluation.
  - The split manifest (`manifest.csv`, SHA-256 `ef881d50…bf9b27f2` in run 1) lists every image with its hash.
- **Held-out images are not loaded until the protocol is frozen.**
- Streams are synthetic sequences of held-out images at 5% defect prevalence. Images are drawn without replacement within a stream, the shift starts at 30% of the stream, and there are 200 replicates per category and condition. VisA has about 70 held-out defects per category, so streams are short and confidence intervals will be wide; the paper states this.
- MVTec AD is not used (non-commercial licence).

## 4. Preprocessing and detector (frozen)

- **Whole image, geometry kept.** Resize so the long side is 256 px, keeping the aspect ratio, and pad to 256 × 256 with constant grey (127). Shifts are applied to the image content **before** padding, so the padding is identical in every condition. Patches whose centres fall in the padding are excluded from the memory bank, from scoring and from the global descriptor.
- **Detector.** PatchCore-style: ImageNet WideResNet-50-2 (torchvision weights), layer-2 and layer-3 patch features, fixed random projection to 384 dimensions, memory bank from a random 10% of memory-normal patches. Image score = maximum nearest-neighbour patch distance over content patches.
- **Decision thresholds**, per category, from clean calibration normals only:
  - **auto-reject** if score > t_rej, the 99th percentile (target false rejection 1%);
  - otherwise **auto-pass**, unless a review policy selects the part.
  - Target and realised false-rejection rates are both reported.

## 5. Review policies and capacity

All policies share the same capacity:
- a total review budget of B × stream length, with B = 10% (primary) and 5% and 20% as sensitivity analyses;
- a rolling cap of 2 × B × 50 reviews in any 50 consecutive parts.

When a policy wants to review a part but capacity is used up, the part gets its automatic decision, except in the P3 case below.

- **P1 static.** Review parts with t_band < score ≤ t_rej, where t_band is the (99 − 100B)th percentile of clean calibration scores, so clean review use ≈ B.
- **P2 monitor only.** Same decisions as P1, warnings logged. Identical to P1 by construction; reported for transparency.
- **P3 drift-triggered.** Without a warning, review a narrower band (the (99 − 50B)th percentile up to t_rej), which saves capacity. With an active warning:
  - review **parts that would be auto-rejected**;
  - if capacity is exhausted, **hold** those parts (quarantine for later review) instead of rejecting them;
  - parts in the P1 band are still reviewed when capacity allows.
  - P3 is run with each monitor (P3-M1, P3-M2).
- **P4u uncertainty control.** Review parts whose log-score lies within δ of log t_rej, with δ sized for review use B on clean calibration data. No drift information.
- **P4r random control.** Review each part with probability B. No drift information.

**Hold, pause and quarantine.** Holds are counted as a separate outcome with their throughput cost. A full line-stop policy (stop when the hold rate exceeds a limit) may be added as a secondary arm *(decide before freeze)*.

**Warning reset.** In feasibility, a warning stays active to the end of the stream. A reset rule (for example, after recalibration or after m consecutive in-control windows) *(fix before freeze)*.

## 6. Shifts (fixed levels, all reported)

Applied to good and defective images alike, to the content before padding:

| Family | Levels |
|---|---|
| Illumination (brightness factor) | 0.55, 0.70, 0.85, 1.10, 1.25 |
| Blur (Gaussian radius, px at 256) | 0.5, 1.0, 1.5, 2.5 |
| Alignment (translation px, rotation °) | (2, 0.5), (4, 1), (8, 2), (16, 3) |
| S5 gradual ramp | blur 0.5 → 1.0 → 1.5 → 2.5 in four equal stream segments |

Alignment uses reflect padding around the content before rotation and translation, so no artificial borders appear.

**Effect classes** (offline, from development labels; thresholds fixed in draft 0.3 before run 2):
- *false-reject-inducing* if the false-rejection rate at t_rej rises by 0.10 or more over clean;
- *recall-reducing* if defect recall at t_rej drops by 0.10 or more;
- otherwise *no material effect*.

Each category–level pair gets its own class; no level is dropped for being unhelpful.

**Defect evidence.** For each development defect with a VisA mask, compute the mean absolute Laplacian inside the mask before and after the shift (the mask is moved with alignment shifts). Report the share of defects whose evidence falls below half. Shift levels that remove evidence are reported and flagged, not tuned away.

## 7. Drift monitors (label-free)

- **M1 descriptor monitor.** Log of the mean standardised squared distance between the image's global layer-3 descriptor (content only) and the memory-normal mean, standardised on clean calibration normals. One-sided CUSUM, k = 0.5.
- **M2 score monitor (comparison).** Log detector score standardised on clean calibration normals. Two-sided CUSUM, k = 0.5.
- **Threshold h**: chosen by bootstrap from clean calibration normals for a **full-stream** false-warning probability of 5% or less at the actual stream length. The realised full-stream false-warning rate on clean development streams is reported. Calibration streams contain no defects, so defects in real streams can themselves raise warnings; the S0 results measure this.

Labels are used only for offline evaluation. A warning is never described as proof that accuracy has dropped.

## 8. Simulated reviewers

Three settings:
- perfect (upper bound);
- sensitivity 0.90 / specificity 0.95;
- sensitivity 0.75 / specificity 0.90.

These are assumptions, not measured inspector performance.

## 9. Outcomes

**Primary (reported separately, per hypothesis):**
- **false-rejection rate:** good parts finally rejected (auto or by a reviewer), as a share of good parts;
- **escape rate:** defective parts finally released, as a share of defective parts.

**Secondary:**
- hold rate;
- review use and peak 50-part load;
- monitor full-stream false warnings (S0), detection rate and delay after onset;
- defect-evidence loss;
- per-category results;
- the cost analysis.

## 10. Analysis

- Paired streams: the same images, order, onset and seeds for every policy.
- 95% bootstrap confidence intervals over source images within categories.
- **Main results include all 12 categories.** A designated secondary analysis covers categories with development AUROC ≥ 0.85. In run 1 the two weak categories were capsules (0.51) and macaroni2 (0.75).
- No held-out labels are used to choose thresholds, levels, policies or hypotheses.

## 11. Reproducibility and hardware

- Pinned packages, model weights, dataset hash, split manifest, stream generator and evaluation code.
- Runs on GitHub Actions; results are printed to the job log as JSON as well as stored as artifacts.
- Runner timings are labelled as not representing edge hardware.

## 12. Prior work

See draft 0.2 table. Status unchanged:
- **Verified:** the KIT / Fraunhofer IOSB two-threshold work, the CVPR 2025 Workshops benchmark-gap paper, arXiv 2608.17775, the Int. J. Adv. Manuf. Technol. 2025 paper and arXiv 2605.24251.
- **Reported by the reviewer and to be confirmed:**
  - Kınalıoğlu (2026): the author's reviewer reports that it was located and verified;
  - the self-healing PatchCore paper (2026).

## 13. Scope and limits

- Traceability is discussed with reference to IATF 16949. The study does not claim compliance, use at any company, validation with real operators, or medical-device suitability.
- Conclusions are limited to VisA, the synthetic shifts, the simulated reviewers and the hardware actually used.

## 14. Freeze checklist

The protocol is frozen only when every item is shown in a feasibility run on development and calibration data:

1. Whole-image, aspect-preserving preprocessing implemented and checked.
2. Full-stream false warnings measured correctly for clean streams.
3. All 12 categories retained; weak categories identified.
4. Graded shift levels fixed in advance and all reported.
5. Escapes and false rejections both measurable and reported separately.
6. Review policies handle parts above t_rej (P3 reviews or holds them).
7. Budgets, caps and comparison policies fully specified.
8. No held-out image used for any choice.

## Changes from draft 0.2

1. Title and objective now cover both error types.
2. H1 is split into H1a (false rejection) and H1b (escape). H2 is kept, and H3 (hardware) is added as untested. The cost analysis is secondary.
3. Centre-cropping is replaced by aspect-preserving resize and padding, with padding excluded from scoring. Run 1's crop probably removed edge defects.
4. A fixed grid of 13 shift levels in three families plus a gradual ramp replaces single levels. Effect classes have fixed thresholds.
5. A defect-mask evidence check is added.
6. P3 may review, or hold, parts above t_rej during a warning. Overflow behaviour is defined for all policies, and holds are a reported outcome.
7. P4 has an uncertainty arm and a random arm, with identical capacity limits.
8. Monitor thresholds are set for full-stream false warnings. Clean-stream false warnings are counted over the whole stream (run 1 counted only before the nominal onset).
9. A score-based monitor (M2) is added as a comparison.
10. All 12 categories stay in the main analysis; the AUROC ≥ 0.85 subset is secondary.
11. The S5 ramp is reported as a stream-level condition, with image-level fields marked not applicable instead of NaN.
