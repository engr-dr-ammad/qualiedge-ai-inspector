# Research protocol, draft 0.2 (not frozen)

**Title:** Checking the Checker: Cost-Constrained Drift-Triggered Human Review for Edge AI Visual Inspection
**Author:** Ammad Aslam, QualiEdge AI
**Status:** proposed protocol. No results reported. Implementation details marked *(set in feasibility)* will be fixed, and this file dated and archived on Zenodo, before any held-out evaluation.
**Application focus:** automotive and general industrial manufacturing.

Changes from draft 0.1 are listed at the end.

## 1. Objective

Find out whether label-free monitoring of image-distribution changes improves visual inspection decisions by re-allocating a fixed human-review capacity when imaging conditions change. The detector stays frozen throughout. The study is about the decision policy, not about retraining or adapting the model.

## 2. Hypotheses

**H1 (primary).** Under controlled distribution shifts, a drift-triggered review policy (P3) releases a smaller share of defective parts than a static review policy (P1) and than a budget-matched control (P4), without exceeding the same total review budget.

**H0.** P3 does not reduce the defective-part escape rate relative to P1 and P4 under the same budget.

**H2 (secondary).** Under a harmless change (S1), P3 does not raise the review rate or the false-rejection rate relative to P1 by more than a pre-set margin *(set in feasibility)*.

Negative and mixed results will be reported.

## 3. Data

- Primary dataset: Amazon VisA, 12 categories, official archive `VisA_20220922.tar` (CC BY 4.0, AWS Registry of Open Data). The archive SHA-256 is recorded by the feasibility run.
- Split at the original-image level, fixed seed 20261128, per category: normals 60% memory bank / 10% calibration / 10% development / 20% held-out evaluation; defects 30% development / 70% held-out evaluation. Transformed copies of one source image stay in that image's partition. `manifest.csv` lists every image with its partition and SHA-256.
- Held-out evaluation images are not loaded before the protocol is frozen.
- Inspection streams are synthetic sequences built from held-out images at a fixed defect prevalence *(set in feasibility; default 5%)*. They are not real production sequences. Because VisA has about 100 defective images per category, stream length and the number of distinct defects per stream are limited; the analysis reports how many distinct images each stream uses and whether any are reused.
- MVTec AD is CC BY-NC-SA 4.0 and will not be used in this study.

## 4. Detector (frozen)

PatchCore-style: ImageNet-pretrained WideResNet-50-2 (torchvision weights), layer-2 and layer-3 patch features, fixed random projection to 384 dimensions, memory bank from the memory normals (random 10% subsample in feasibility; greedy coreset is an option for the final run), image score = maximum nearest-neighbour patch distance. Images are resized to 256 on the short side and centre-cropped to 224.

Decision bands per category, set on clean calibration normals only:
- **auto-reject** if score > t_rej, the 99th percentile of calibration normal scores (target false rejection 1%);
- otherwise **auto-pass**, unless the review policy selects the part for **human review**.

Target and realised (held-out) false-rejection rates are both reported.

## 5. Review policies (same total review budget B)

- **P1 static:** review the parts whose scores fall in a fixed band just below t_rej, sized so that the expected review rate on clean calibration data equals B.
- **P2 monitor only:** same decisions as P1; drift warnings are logged but not acted on. P2 makes identical decisions to P1 by construction and is reported for transparency only.
- **P3 drift-triggered:** while a drift warning is active, widen the review band (or switch to reviewing a fixed share of all parts) up to a short-term cap; outside warnings, use a narrower band so that total use stays within B. Exact rule and cap *(set in feasibility)*.
- **P4 budget-matched control:** same total budget and the same short-term cap as P3, allocated without drift information (uncertainty-based selection, plus a random-allocation arm as a sanity check).

Budget B = 10% of inspected parts (primary); 5% and 20% as sensitivity analyses. Budget is enforced over each stream, with a rolling-window cap on short-term load *(window and cap set in feasibility)*. Realised review use is reported separately from the cap.

## 6. Distribution-shift scenarios

Applied to both good and defective images, after resize and crop:
- S0 stable;
- S1 mild brightness +10% (intended harmless);
- S2 brightness −35% and contrast −30%;
- S3 Gaussian blur (radius 2 px at 224 px);
- S4 small camera shift (12 px, 8 px) and 3° rotation;
- S5 gradual blur ramp in four steps.

Whether each shift is harmless or harmful is decided offline from labels (change in defect recall at t_rej), not from its name. Transformations that hide a labelled defect will be flagged by visual spot checks of a fixed random sample.

Shift onset positions and stream lengths *(set in feasibility)*.

## 7. Drift monitor (label-free)

Primary monitor: log of the mean standardised squared distance between an image's global layer-3 descriptor and the mean of the memory normals; standardised on clean calibration normals; one-sided CUSUM (k = 0.5) with threshold h chosen on bootstrapped clean calibration streams for a false-warning rate of 5% or less per stream. Comparison monitors: the same CUSUM on the detector's image score, and a windowed two-sample test on descriptors *(set in feasibility)*.

Labels are used only to evaluate the monitor offline. A warning is never described as proof that accuracy has dropped.

## 8. Simulated human review

Primary analysis with simulated reviewers: perfect (upper bound); sensitivity 90% / specificity 95%; sensitivity 75% / specificity 90%. These are assumptions, not measured inspector performance. No claims about real reviewers or review time without a separate user study.

## 9. Outcomes

**Primary:** defective-part escape rate, meaning defective parts finally released (auto-passed, or reviewed and wrongly passed) as a share of all defective parts in the stream.

**Secondary:**
- total and peak short-term review rate;
- false rejection of good parts, counted separately for auto-reject and for review errors;
- drift warnings during S0 and S1;
- detection delay in images, and missed harmful shifts;
- end-to-end latency and memory use;
- per-category results and a simple cost model with stated unit costs.

## 10. Analysis

- All policies run on paired streams: same source images, shift schedules and seeds.
- Report paired differences with 95% confidence intervals from a bootstrap over source images within categories, plus per-category results.
- No held-out labels are used to choose thresholds, policy variants or hypotheses.

## 11. Hardware and reproducibility

- Pin the environment, model weights, package versions, dataset hash, split manifest, stream generator and evaluation scripts.
- Edge performance is claimed only after running the full pipeline on a named device (processor, RAM, model size, batch size, end-to-end latency including preprocessing). GitHub-runner timings are labelled as such.
- Archive this protocol with a date before the final run.

## 12. Relation to prior work (to be completed by the full search)

| Work | Overlap | Status of our check |
|---|---|---|
| Zander, Pan, Birnstill, Beyerer (KIT / Fraunhofer IOSB): two outlier-score thresholds with human inspection between them, cost model | Three-way decisions | Verified |
| Baitieva et al., CVPR 2025 Workshops: benchmark vs industrial reality | Robustness gap | Verified |
| Training-free human-in-the-loop AD via memory-bank correction (arXiv 2608.17775, 2026) | Human feedback corrects the detector | Verified |
| Human feedback under changed data distributions in quality monitoring (Int. J. Adv. Manuf. Technol., 2025, doi 10.1007/s00170-025-15786-3) | Human feedback triggered by risk, model adaptation | Verified |
| Continual anomaly detection benchmark with edge profiling (arXiv 2605.24251, 2026) | Drift protocol, edge hardware | Verified |
| Kınalıoğlu, Risk-calibrated few-shot IAD with human-in-the-loop inspection (J. Adv. Res. Nat. Appl. Sci., 12(3), 2026) | Three-way decisions, VisA, shifts, simulated reviewer errors | Reported by reviewer; DOI to be confirmed by the author |
| Self-healing human-in-the-loop PatchCore for drift-robust inspection (2026 conference, IEEE Xplore) | Drift triggers human annotation and model update | Reported by reviewer; not yet located by us, to be confirmed |

Intended distinction: the detector stays frozen, and the study measures whether changing the review policy in response to a drift warning lowers escapes at equal review budget, compared with budget-matched controls. This is a research question, not a claimed invention.

## 13. Scope and limits

- The audit-record design will be discussed in relation to traceability practice, including IATF 16949. The study does not claim IATF 16949 compliance, use at BMW or any other company, validation with real operators, or suitability for medical devices.
- Conclusions are limited to VisA, the synthetic shifts, the assumed reviewer behaviour and the hardware actually tested.

## Changes from draft 0.1

1. Decision bands and the P1/P3/P4 rules are written out, and P2 is marked as identical in decisions to P1.
2. P4 now has an uncertainty-based arm and a random arm, both with the same cap as P3.
3. H2 is added to test the harmless-shift case directly.
4. The defect prevalence of streams is fixed, and image reuse is reported, because VisA's defect count limits stream length.
5. The detector, image size and the order of shifts (after resize and crop) are specified.
6. The monitor reference is fitted on memory normals and standardised on calibration normals. In smoke tests, fitting and standardising on small calibration halves caused false warnings in stable streams.
7. MVTec AD is excluded because of its non-commercial licence.
8. The prior-work table shows which items are verified and which still need confirmation.
