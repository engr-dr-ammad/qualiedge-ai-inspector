# Checking the Checker (paper 2), work in progress

Working title: *Checking the Checker: Cost-Constrained Drift-Triggered Human Review for Edge AI Visual Inspection*

Status: **feasibility stage. No confirmatory results.** The protocol (`PROTOCOL.md`, draft 0.2) is not yet frozen.

## What this folder contains

| File | Purpose |
|---|---|
| `PROTOCOL.md` | Pre-registration draft: hypothesis, policies, shift scenarios, metrics, analysis plan |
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

## Feasibility questions

1. How many development and calibration images does each category leave, and how long can a
   monitoring stream be without reusing images?
2. How well does a PatchCore-style detector (frozen ImageNet WideResNet-50-2 features, random
   10% memory-bank subsample) separate good and defective development images?
3. Which imaging changes are harmless and which are harmful at a fixed calibrated threshold?
4. Can a label-free monitor (standardised distance of a global image descriptor, one-sided CUSUM)
   flag those changes within a short stream without warning during stable conditions?

Runner timings are reported, but a GitHub-hosted runner is not an edge device.

## AI assistance

Code and protocol drafts were prepared with help from an AI assistant (Claude, Anthropic) and
reviewed by the author, Ammad Aslam, who is responsible for the work.
