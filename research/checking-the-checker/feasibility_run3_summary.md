# Feasibility run 3 (protocol draft 0.4), development and calibration data only

GitHub Actions run 46141619165, commit e611be1, 28 Nov 2026, 12 parallel jobs (one per category).
VisA_20220922.tar sha256: 2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362

Per-category manifest SHA-256:

- manifest_candle.csv sha256: 9b44d3aba92166b71f509754558f4933315018c58bc6f416314555d122747c49
- manifest_capsules.csv sha256: 34533de419491dcb54ed8827415b0a9ab77221246f6d32c70ce71604d8999bfa
- manifest_cashew.csv sha256: ed35014ec4e8d8b2846dce5e0ccd51d733dec4bd2c42dd642d15efb93b6f31ae
- manifest_chewinggum.csv sha256: df8a6b6349774bb0cbb57b616664eefa4a8386e16682e41710e9e26d10c54ecd
- manifest_fryum.csv sha256: 46661e65d782856c1377e5e04f17b43ef29d82ee6fb487aee02771216502911f
- manifest_macaroni1.csv sha256: 24c73286b5f7c3a0a19e8c1468ccafcdadca204fda4db79791167d101204b297
- manifest_macaroni2.csv sha256: 96d669f7fa11b23ee56b47299e25d91f9bbe491b0aabbaf736b3493e50b0da37
- manifest_pcb1.csv sha256: 35536345bd4d21d60780332248ca6142a714652cd2e64ba2237aec5dbd5699c1
- manifest_pcb2.csv sha256: bfeeba904e5cc4c41c799100fca920b0fc854a2c1b0a933099721089b26e2100
- manifest_pcb3.csv sha256: 65b4172b83cee45d42a560ab373fc38cecbd79c9ceb6a68426f72b3ea85e54c0
- manifest_pcb4.csv sha256: 4dc60c38d208b51c74f6a9251f94ea5cc9a40f90cc0305146c4711b0f3f1522b
- manifest_pipe_fryum.csv sha256: 947f17a18620f71dc3ee8e09573d2b7dd0477760e85d46affb7720a4a14bb9cd

## Implementation problem found in this run

P3 respected the shared inspection budget during the stream, but held parts still queued at the end were reinspected after the stream outside that budget (about 8-10 extra inspections per stream of about 81-84 parts, against a budget of about 8). P3 therefore used roughly twice the human capacity of P1 and P4 in the H1a and H1b groups. The policy comparisons and the cost grid below are confounded by this and must not be read as evidence for or against P3. Draft 0.5 must count post-stream reinspections against the same budget.

Generated with `analyze_feasibility.py` from the per-category JSON printed in the job logs.


## Resolution comparison (clean development data)

| Category | AUROC 256 | AUROC 384 | Recall@t 256 | Recall@t 384 | Small recall 256 | Small recall 384 | ms/img 256 | ms/img 384 | bank MB 256 | bank MB 384 |
|---|---|---|---|---|---|---|---|---|---|---|
| candle | 0.9393 | 0.9647 | 0.5333 | 0.6667 | 0.3 | 0.3 | 366.0686 | 1450.1352 | 815.625 | 1856.25 |
| capsules | 0.5459 | 0.5142 | 0.0667 | 0.2 | 0.0 | 0.0 | 293.4954 | 850.3704 | 372.2812 | 812.25 |
| cashew | 0.9087 | 0.956 | 0.6333 | 0.7 | 0.6 | 0.7 | 334.7025 | 1059.4741 | 421.875 | 928.125 |
| chewinggum | 0.9493 | 0.9473 | 0.9333 | 0.9333 | 0.8 | 0.8 | 244.3286 | 791.0083 | 368.0625 | 849.375 |
| fryum | 0.8947 | 0.914 | 0.6667 | 0.7333 | 0.1 | 0.2 | 249.8925 | 951.8408 | 309.375 | 675.0 |
| macaroni1 | 0.906 | 0.9467 | 0.2333 | 0.1333 | 0.1818 | 0.0 | 343.0449 | 1092.537 | 618.75 | 1350.0 |
| macaroni2 | 0.7113 | 0.7207 | 0.0 | 0.0 | 0.0 | 0.0 | 395.8978 | 1587.999 | 618.75 | 1350.0 |
| pcb1 | 0.9767 | 0.991 | 0.4667 | 0.8 | 0.2 | 0.5 | 308.8639 | 1088.7125 | 677.25 | 1523.8125 |
| pcb2 | 0.925 | 0.945 | 0.6667 | 0.7667 | 0.3 | 0.4 | 303.1292 | 1074.7405 | 676.125 | 1521.2812 |
| pcb3 | 0.8766 | 0.9221 | 0.5 | 0.6 | 0.2727 | 0.3 | 348.1653 | 1426.7329 | 566.25 | 1274.0625 |
| pcb4 | 0.992 | 0.998 | 0.9 | 0.9667 | 0.9 | 0.9 | 403.5195 | 1458.9726 | 734.9062 | 1653.5391 |
| pipe_fryum | 0.946 | 0.9887 | 0.7 | 0.9333 | 0.7 | 0.9 | 259.7931 | 840.406 | 393.75 | 885.9375 |

Means: AUROC 0.881 -> 0.901; recall@t 0.525 -> 0.619 (diff +0.094); small-defect recall 0.363 -> 0.417 (diff +0.054); M3 false-alarm prob at 5% prevalence 0.285 -> 0.151.
Pre-set rule (>= 0.05 gain in recall or small-defect recall, no rise in M3 false alarms): **384 px**

## Monitor robustness on clean development streams, 256 px (mean over categories)

| Prevalence | M1 P(>=1 FA) | M2 P(>=1 FA) | M3 P(>=1 FA) | M4 P(>=1 FA) | M3 FA/1000 | M3 windows with alarm |
|---|---|---|---|---|---|---|
| 0%_random | 0.070 | 0.137 | 0.196 | 0.095 | 2.8 | 0.028 |
| 1%_random | 0.121 | 0.316 | 0.213 | 0.103 | 2.9 | 0.029 |
| 1%_clustered | 0.119 | 0.320 | 0.207 | 0.109 | 2.9 | 0.029 |
| 5%_random | 0.279 | 0.617 | 0.285 | 0.207 | 3.9 | 0.041 |
| 5%_clustered | 0.478 | 0.767 | 0.347 | 0.374 | 4.9 | 0.052 |
| 10%_random | 0.457 | 0.758 | 0.411 | 0.413 | 6.0 | 0.064 |
| 10%_clustered | 0.736 | 0.837 | 0.646 | 0.737 | 9.4 | 0.100 |
| 20%_random | 0.668 | 0.820 | 0.633 | 0.732 | 12.1 | 0.126 |
| 20%_clustered | 0.832 | 0.844 | 0.826 | 0.838 | 16.2 | 0.168 |

Categories meeting the 5% target at 5% random prevalence: {'M1': 3, 'M2': 3, 'M3': 6, 'M4': 6}

## Monitor robustness on clean development streams, 384 px (mean over categories)

| Prevalence | M1 P(>=1 FA) | M2 P(>=1 FA) | M3 P(>=1 FA) | M4 P(>=1 FA) | M3 FA/1000 | M3 windows with alarm |
|---|---|---|---|---|---|---|
| 0%_random | 0.172 | 0.088 | 0.073 | 0.098 | 1.0 | 0.010 |
| 1%_random | 0.180 | 0.285 | 0.091 | 0.120 | 1.4 | 0.014 |
| 1%_clustered | 0.188 | 0.283 | 0.095 | 0.127 | 1.4 | 0.014 |
| 5%_random | 0.284 | 0.617 | 0.151 | 0.200 | 2.2 | 0.023 |
| 5%_clustered | 0.492 | 0.793 | 0.236 | 0.431 | 3.3 | 0.035 |
| 10%_random | 0.439 | 0.765 | 0.287 | 0.362 | 3.9 | 0.042 |
| 10%_clustered | 0.738 | 0.844 | 0.596 | 0.768 | 8.0 | 0.085 |
| 20%_random | 0.664 | 0.835 | 0.645 | 0.745 | 9.9 | 0.103 |
| 20%_clustered | 0.830 | 0.870 | 0.821 | 0.841 | 14.6 | 0.151 |

Categories meeting the 5% target at 5% random prevalence: {'M1': 5, 'M2': 3, 'M3': 7, 'M4': 5}

## Effect classes at 384 px (fixed threshold / after re-tune)

Fixed threshold: {'false-reject-inducing': 65, 'no material effect': 91}  
After re-tune: {'no material effect': 101, 'recall-reducing': 54, 'false-reject-inducing': 1}

## Contrast-based defect evidence (median ratio after/before, mean over categories)

| Shift | all defects | small defects |
|---|---|---|
| I055 | 0.977 | 0.962 |
| I070 | 0.987 | 0.979 |
| I085 | 0.994 | 0.991 |
| I110 | 1.001 | 1.003 |
| I125 | 0.979 | 0.991 |
| B05 | 0.986 | 0.935 |
| B10 | 0.932 | 0.820 |
| B15 | 0.858 | 0.688 |
| B25 | 0.735 | 0.530 |
| A02 | 0.985 | 0.973 |
| A04 | 0.984 | 0.969 |
| A08 | 0.984 | 0.972 |
| A16 | 0.983 | 0.949 |

## Policy outcomes by effect class (reviewer 0.90/0.95, mean over category-shift pairs)

### H1a: fixed threshold, false-reject-inducing (n = 65 category-shift pairs)

| Policy | escape | false reject | hold | inspections | delay per held | post-stream reinsp. |
|---|---|---|---|---|---|---|
| P1 | 0.076 | 0.617 | 0.000 | 0.056 | nan | 0.00 |
| P3_M3 | 0.116 | 0.429 | 0.135 | 0.229 | 42.2 | 9.83 |
| P3_M1 | 0.118 | 0.427 | 0.135 | 0.230 | 47.8 | 9.85 |
| P4u | 0.085 | 0.592 | 0.000 | 0.066 | nan | 0.00 |
| P4r | 0.120 | 0.570 | 0.000 | 0.083 | nan | 0.00 |
### H1b: re-tuned, recall-reducing (n = 54 category-shift pairs)

| Policy | escape | false reject | hold | inspections | delay per held | post-stream reinsp. |
|---|---|---|---|---|---|---|
| P1 | 0.354 | 0.122 | 0.000 | 0.093 | nan | 0.00 |
| P3_M3 | 0.298 | 0.094 | 0.110 | 0.201 | 38.3 | 7.98 |
| P3_M1 | 0.343 | 0.037 | 0.111 | 0.204 | 43.2 | 8.12 |
| P4u | 0.379 | 0.107 | 0.000 | 0.094 | nan | 0.00 |
| P4r | 0.417 | 0.110 | 0.000 | 0.084 | nan | 0.00 |
### H2: fixed threshold, no material effect (n = 91 category-shift pairs)

| Policy | escape | false reject | hold | inspections | delay per held | post-stream reinsp. |
|---|---|---|---|---|---|---|
| P1 | 0.265 | 0.034 | 0.000 | 0.091 | nan | 0.00 |
| P3_M3 | 0.306 | 0.013 | 0.031 | 0.120 | 19.6 | 2.47 |
| P3_M1 | 0.314 | 0.011 | 0.033 | 0.122 | 21.2 | 2.65 |
| P4u | 0.276 | 0.026 | 0.000 | 0.091 | nan | 0.00 |
| P4r | 0.345 | 0.031 | 0.000 | 0.084 | nan | 0.00 |

H2 point differences P3_M3 - P1: false reject -0.0209 (margin 0.01); review+hold +0.0595 (margin 0.02). Confidence bounds need per-stream data and are not computed in feasibility.

## Cost grid (hypothetical unit costs; reviewer 0.90/0.95)

fixed / false-reject-inducing: lowest-cost policy across 162 grid cells: {'P3_M1': 80, 'P3_M3': 30, 'P4r': 12, 'P4u': 12, 'P1': 28}; P3_M3 cost relative to P1: median 0.90, range 0.74-1.30

retune / recall-reducing: lowest-cost policy across 162 grid cells: {'P3_M1': 71, 'P4u': 22, 'P3_M3': 55, 'P1': 14}; P3_M3 cost relative to P1: median 0.97, range 0.85-1.71

