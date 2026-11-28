# Checking the Checker (paper 2), work in progress

Working title: *Checking the Checker: Cost-Constrained Drift Monitoring and Human Review for Reliable Industrial Visual Inspection*

Status: **feasibility stage. No confirmatory results.** The protocol (`PROTOCOL.md`, draft 0.4) is not yet frozen.

## What this folder contains

| File | Purpose |
|---|---|
| `PROTOCOL.md` | Pre-registration draft 0.4 with full change log |
| `feasibility_run2_log.txt` | Summary of feasibility run 2 (draft 0.3 design) |
| `feasibility_run1_log.txt` | Summary of feasibility run 1 (draft 0.2 design, centre crop) |
| `feasibility.py` | Feasibility study on development and calibration images only |
| `requirements.txt` | Pinned packages (PyTorch is installed separately as a CPU build) |
| `../../.github/workflows/checker-feasibility.yml` | Runs the feasibility study on a GitHub-hosted runner |

## Data

Amazon VisA (Visual Anomaly), downloaded from Amazon's official open-data bucket
(`s3://amazon-visual-anomaly/VisA_20220922.tar`, listed under CC BY 4.0 on the AWS Registry of Open Data).
Cite: Zou, Jeong, Pemula, Zhang, Dabeer, *SPot-the-Difference Self-Supervised Pre-training for Anomaly
Detection and Segmentation*, ECCV 2022.

The split is made at the original-image level with a fixed seed. Per category:
normal images 60% memory bank, 10% calibration, 10% development, 20% held-out evaluation;
defective images 30% development, 70% held-out evaluation.
The feasibility run writes `manifest.csv` with a SHA-256 hash for every image.
**Held-out evaluation images are never loaded or scored before the protocol is frozen.**

## Feasibility run 3 (draft 0.4)

One GitHub Actions job per category. It compares 256 and 384 px input, tests the threshold re-tune
scenario against a fixed-threshold control, simulates a hold queue with reinspection and delay,
adds window-median monitors with a defect-prevalence robustness grid, and replaces the edge-based
defect-evidence check with a contrast-based one.

Runner timings are reported, but a GitHub-hosted runner is not an edge device.

## AI assistance

Code and protocol drafts were prepared with help from an AI assistant (Claude, Anthropic) and
reviewed by the author, Ammad Aslam, who is responsible for the work.
