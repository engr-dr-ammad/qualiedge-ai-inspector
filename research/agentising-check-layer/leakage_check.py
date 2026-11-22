"""Split-sensitivity check for the agentising experiments.

run_all.py uses random splits for milling and hydraulic, calibrates the turbofan
threshold on engines that were also used for fitting, and starts the SKAB test
window directly after commissioning. Each of these can make results look better
than they are, because neighbouring samples are correlated. This script reruns
those four machines with stricter splits and prints both versions side by side.
The chemical plant (Tennessee Eastman) already uses separate simulation runs for
fitting, calibration and testing, so it is not repeated here.
"""
import glob, json, os
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get("DATA_DIR", os.path.join(HERE, "data"))
FAR = 0.01


class Checks:
    def __init__(self, Xtr, Xval, raw_cols=None, k=5):
        self.sc = StandardScaler().fit(Xtr)
        self.nn = NearestNeighbors(n_neighbors=k).fit(self.sc.transform(Xtr))
        self.raw = raw_cols if raw_cols is not None else list(range(Xtr.shape[1]))
        self.t_ai = np.quantile(self.ai(Xval), 1 - FAR)
        self.t_lim = np.quantile(self.lim(Xval), 1 - FAR)

    def ai(self, X):
        return self.nn.kneighbors(self.sc.transform(X))[0].mean(1)

    def lim(self, X):
        return np.abs(self.sc.transform(X)[:, self.raw]).max(1)

    def flags(self, X):
        return self.ai(X) > self.t_ai, self.lim(X) > self.t_lim


def first_run(flags, n):
    c = 0
    for i, f in enumerate(flags):
        c = c + 1 if f else 0
        if c >= n:
            return i - n + 1
    return None


out = {}

# 1. Milling: random split (as in the paper) vs time-ordered split (first 60% of rows fit, last 40% test)
d = pd.read_csv(f"{D}/ai4i/ai4i.csv")
d.columns = ["Type", "Tair", "Tproc", "rpm", "torque", "wear", "fail"]
d["power"] = d.torque * d.rpm * 2 * np.pi / 60
d["dT"] = d.Tproc - d.Tair
d["strain"] = d.wear * d.torque
raw = ["Tair", "Tproc", "rpm", "torque", "wear"]
feat = raw + ["power", "dT", "strain"]
for split in ["random", "time-ordered"]:
    base = d.sample(frac=1, random_state=3) if split == "random" else d
    cut = int(len(d) * 0.6)
    tr, te = base.iloc[:cut], base.iloc[cut:]
    h = tr[tr.fail == 0]
    if split == "random":
        h = h.sample(frac=1, random_state=1)
        htr, hval = h.iloc[: len(h) // 2], h.iloc[len(h) // 2:]
    else:  # calibration block after the fitting block, still before the test block
        htr, hval = h.iloc[: len(h) * 2 // 3], h.iloc[len(h) * 2 // 3:]
    f = te.fail.values == 1
    for name, cols in [("raw", raw), ("physics", feat)]:
        ck = Checks(htr[cols].values, hval[cols].values, raw_cols=list(range(5)))
        a, l = ck.flags(te[cols].values)
        out[f"milling/{split}/{name}"] = dict(lim_det=l[f].mean(), lim_fa=l[~f].mean(), ai_det=a[f].mean(),
                                              ai_fa=a[~f].mean(), both_det=(a | l)[f].mean(), both_fa=(a | l)[~f].mean())

# 2. Hydraulic: random healthy split vs time-ordered healthy split
prof = pd.read_csv(f"{D}/hyd/NewProfile.txt", sep=r"\s+", header=None, names=["i", "cool", "valve", "pump", "acc", "stable"])
def cyc_feats(M):
    t = np.arange(M.shape[1]); slope = np.polyfit(t, M.T, 1)[0]
    return np.c_[M.mean(1), M.std(1), M.min(1), M.max(1), slope]
X = np.hstack([cyc_feats(np.loadtxt(f"{D}/hyd/{s}.txt")) for s in ["CE", "CP", "TS3", "TS4", "FS2"]])
healthy = ((prof.cool == 100) & (prof.valve == 100) & (prof.pump == 0)).values
idx = np.where(healthy)[0]
cooler = ((prof.cool < 100) & (prof.valve == 100) & (prof.pump == 0)).values
for split in ["random", "time-ordered"]:
    hid = np.random.default_rng(7).permutation(idx) if split == "random" else idx
    ck = Checks(X[hid[:150]], X[hid[150:220]], raw_cols=[i * 5 for i in range(5)])
    a, l = ck.flags(X)
    te = hid[220:]
    out[f"hydraulic/{split}"] = dict(lim_fa=l[te].mean(), ai_fa=a[te].mean(), both_fa=(a | l)[te].mean(),
                                     cooler_lim=l[cooler].mean(), cooler_ai=a[cooler].mean())

# 3. Turbofan: threshold calibrated on the fitting engines (paper) vs on 20 separate engines
cols = ["unit", "cyc", "o1", "o2", "o3"] + [f"s{i}" for i in range(1, 22)]
tr = pd.read_csv(f"{D}/cmapss/train_FD001.txt", sep=r"\s+", header=None, names=cols)
sens = [f"s{i}" for i in [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]]
tr[sens] = tr.groupby("unit")[sens].transform(lambda s: s.rolling(5, min_periods=1).mean())
def turbofan(units, split):
    fit_u, test_u = units[:70], units[70:]
    if split == "same engines":
        hh = tr[tr.unit.isin(fit_u) & (tr.cyc <= 50)]
        hv = hh.sample(frac=0.3, random_state=2); hfit = hh.drop(hv.index)
    else:
        hfit = tr[tr.unit.isin(fit_u[:50]) & (tr.cyc <= 50)]
        hv = tr[tr.unit.isin(fit_u[50:]) & (tr.cyc <= 50)]
    ck = Checks(hfit[sens].values, hv[sens].values)
    res = {"ai": [], "lim": [], "early_ai": 0, "early_lim": 0}
    for u in test_u:
        e = tr[tr.unit == u]; life = int(e.cyc.max())
        a, l = ck.flags(e[sens].values)
        for flags, key in [(a, "ai"), (l, "lim")]:
            i = first_run(flags, 5)
            if i is not None:
                res[key].append(life - int(e.cyc.iloc[i]))
                if e.cyc.iloc[i] <= 50: res[f"early_{key}"] += 1
    return dict(warned_ai=len(res["ai"]), lead_ai=float(np.median(res["ai"])), early_ai=res["early_ai"],
                warned_lim=len(res["lim"]), lead_lim=float(np.median(res["lim"])), early_lim=res["early_lim"])

r = np.random.default_rng(7); r.permutation(idx)          # same random stream as run_all.py
paper_units = r.permutation(tr.unit.unique())
for split in ["same engines", "separate engines"]:
    out[f"turbofan/{split}"] = turbofan(paper_units, split)
    runs = [turbofan(np.random.default_rng(100 + s).permutation(tr.unit.unique()), split) for s in range(10)]
    out[f"turbofan/{split}/10 splits"] = dict(
        warned_ai_min=min(x["warned_ai"] for x in runs), lead_ai_min=min(x["lead_ai"] for x in runs),
        lead_ai_max=max(x["lead_ai"] for x in runs), early_ai_max=max(x["early_ai"] for x in runs),
        lead_lim_min=min(x["lead_lim"] for x in runs), lead_lim_max=max(x["lead_lim"] for x in runs),
        early_lim_max=max(x["early_lim"] for x in runs))

# 4. SKAB: test starts at sample 400 (paper) vs at 410, so no rolling window overlaps the calibration data
S = f"{D}/skab/data"
sc = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"]
def roll(df):
    r = df[sc].rolling(10, min_periods=1)
    return np.c_[r.mean().values, r.std().fillna(0).values]
FREE = roll(pd.read_csv(f"{S}/anomaly-free/anomaly-free.csv", sep=";"))
for start in [400, 410]:
    t = dict(ev=0, ev_ai=0, ev_lim=0, fp_ai=0, fp_lim=0, neg=0)
    for f in sorted(glob.glob(f"{S}/valve*/*.csv") + glob.glob(f"{S}/other/*.csv")):
        df = pd.read_csv(f, sep=";"); y = df.anomaly.values == 1
        if not y.any() or y[:400].any():
            continue
        F = roll(df)
        ck = Checks(np.r_[FREE, F[10:250]], F[250:400], raw_cols=list(range(8)))
        a, l = ck.flags(F[start:]); y = y[start:]
        t["ev"] += 1; t["neg"] += (~y).sum(); t["fp_ai"] += (a & ~y).sum(); t["fp_lim"] += (l & ~y).sum()
        s0 = np.argmax(y)
        for flags, key in [(a, "ai"), (l, "lim")]:
            i = first_run(flags[s0:], 3)
            if i is not None and y[s0 + i]: t[f"ev_{key}"] += 1
    out[f"pump/test from {start}"] = dict(events=t["ev"], caught_ai=t["ev_ai"], caught_lim=t["ev_lim"],
                                          ai_fa=t["fp_ai"] / t["neg"], lim_fa=t["fp_lim"] / t["neg"])

conv = lambda o: float(o) if isinstance(o, (np.floating, float)) else int(o)
json.dump(out, open(os.path.join(HERE, "leakage_results.json"), "w"), indent=1, default=conv)
for k, v in out.items():
    print(f"{k:32s} " + "  ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}" for a, b in v.items()))
