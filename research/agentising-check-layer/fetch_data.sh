#!/usr/bin/env bash
# Downloads the five public datasets from mirrors pinned to fixed commits.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data/ai4i data/hyd data/tep data/cmapss
raw=https://raw.githubusercontent.com
curl -fsSL -o data/ai4i/ai4i.csv "$raw/SaharElloumi/projet_data_mining1/518efb8596d4d837cf9956457abf3b5999a7d113/models/ai4i2020.csv"
H=EngAhmedHady/Machine-Learning-for-Hydraulic-Condition-Monitoring-Systems-Using-MapReduce-Algorithms/7a82c78ca365fc4f0977a275182fdfc6e29f10e3
for f in CE CP TS3 TS4 FS2 NewProfile; do curl -fsSL -o data/hyd/$f.txt "$raw/$H/$f.txt"; done
T=camaramm/tennessee-eastman-profBraatz/0643318858ce7c87292bd59820b459e12a13d009
curl -fsSL -o data/tep/d00.dat "$raw/$T/d00.dat"
for i in $(seq -w 0 21); do curl -fsSL -o data/tep/d${i}_te.dat "$raw/$T/d${i}_te.dat"; done
C=jiaxiang-cheng/PyTorch-LSTM-for-RUL-Prediction/7fe94452c27843f6a7bd1f794dcfb12bfd9d92de/CMAPSSData
for f in train_FD001 test_FD001 RUL_FD001; do curl -fsSL -o data/cmapss/$f.txt "$raw/$C/$f.txt"; done
rm -rf data/skab && git clone -q https://github.com/waico/SKAB data/skab && git -C data/skab checkout -q b2c0d46c2971dcbfe71e26087b6d231998bb91c2
echo "data ready"
