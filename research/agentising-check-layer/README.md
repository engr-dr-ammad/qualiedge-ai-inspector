# Agentising existing machines: AI check layer experiments

Code for the paper *"Agentising Existing Machines: An AI Check Layer for Current Machinery, Tested on Five Industrial Simulations and Test Rigs"* (A. Aslam, 2026).

The experiment compares two detectors on five public machine datasets. Both learn from healthy data only:

- **Limit check:** per-sensor upper and lower limits, as a PLC alarm list would use.
- **AI check:** mean distance to the 5 nearest healthy states (k-NN) on all standardised signals.

Thresholds are set so that each check raises 1% false alarms on a held-out *calibration* set of healthy data. False-alarm rates on the *test* data are measured separately and reported by `report.py`. They can be higher, especially on SKAB.

Only the detection layer is tested here. The agent and the operator-approval workflow described in the paper are not implemented in this code.

## Reproduce

```bash
pip install -r requirements.txt
./reproduce.sh        # downloads data from pinned mirrors, runs everything (~10 s plus download)
```

`reproduce.sh` runs:

1. `fetch_data.sh` downloads the five datasets from GitHub mirrors pinned to fixed commits.
2. `run_all.py` runs the limit check and the AI check alone, writing `results.json`.
3. `COMBINED=1 run_all.py` runs limits + AI together, writing `results_comb.json`.
4. `report.py` prints the summary table used in the paper.
5. `bench.py` times the scoring of one new sample.
6. `figs2.py` redraws the paper figures into `figures/`.

`results.json` and `results_comb.json` in this folder are the outputs reported in the paper. A fresh clone run on 22 Nov 2026 reproduced them byte for byte.

## Data sources (original and pinned mirror)

| Machine | Original | Mirror used (commit) |
|---|---|---|
| CNC milling, AI4I 2020 (Matzka, HTW Berlin) | https://archive.ics.uci.edu/dataset/601 | SaharElloumi/projet_data_mining1 @ 518efb8 |
| Hydraulic rig, ZeMA (Helwig et al.) | https://zenodo.org/records/1323611 | EngAhmedHady/Machine-Learning-for-Hydraulic-Condition-Monitoring-Systems-Using-MapReduce-Algorithms @ 7a82c78 (CE, CP, TS3, TS4, FS2 and profile only) |
| Tennessee Eastman (Downs and Vogel; Braatz data) | Braatz group | camaramm/tennessee-eastman-profBraatz @ 0643318 |
| Turbofan, NASA C-MAPSS FD001 | NASA Prognostics Data Repository | jiaxiang-cheng/PyTorch-LSTM-for-RUL-Prediction @ 7fe9445 |
| Water pump, SKAB (Katser and Kozitsin) | https://github.com/waico/SKAB | waico/SKAB @ b2c0d46 |

The datasets are not redistributed here; please cite the original authors.

Tested with Python 3, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1 and matplotlib 3.11.2.

## Split-sensitivity check

`leakage_check.py` reruns four of the machines with stricter data splits:

- **Milling:** time-ordered rows instead of a random split.
- **Hydraulic rig:** time-ordered healthy cycles instead of a random split.
- **Turbofan:** threshold calibrated on 20 separate engines, plus a spread over 10 random engine splits.
- **Pump test bed:** a 10-sample gap between commissioning and test data.

The chemical plant already uses separate simulation runs for each step, so it is not rerun.

Results are in `leakage_results.json` and `leakage_log.txt`. The paper reports both versions. The stricter splits lower the milling detection rates and the turbofan warning lead. The other two machines barely change.

## AI assistance

The concept, the choice of research question and the final decisions are Ammad Aslam's. Claude (Anthropic) was used throughout:

- writing the experiment code;
- running the experiments;
- the literature and patent search;
- drafting and editing the paper text and figures.

The commits made with Claude carry a `Co-Authored-By` line. They were kept on purpose as a record of that use.
