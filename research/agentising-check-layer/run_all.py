"""AI check layer vs. classic limit alarms on five public machine datasets.

Both checks learn from healthy data only (no failure labels), as a retrofit would.
Both are calibrated to the same false-alarm rate (1%) on held-out healthy data.
  - Baseline "limit check": per-sensor upper/lower limits (what a PLC alarm list does).
  - AI check: k-nearest-neighbour distance to healthy operating states on all
    sensors together (the same principle as QualiEdge AI's image check).
"""
import json, glob, os
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

D = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
FAR = 0.01
COMBINED = os.environ.get("COMBINED") == "1"
rng = np.random.default_rng(7)
R = {}


class Checks:
    def __init__(self, Xtr, Xval, raw_cols=None, k=5):
        self.sc = StandardScaler().fit(Xtr)
        Ztr = self.sc.transform(Xtr)
        self.nn = NearestNeighbors(n_neighbors=k).fit(Ztr)
        self.raw = raw_cols if raw_cols is not None else list(range(Xtr.shape[1]))
        self.t_ai = np.quantile(self.ai(Xval), 1 - FAR)
        self.t_lim = np.quantile(self.lim(Xval), 1 - FAR)

    def ai(self, X):
        return self.nn.kneighbors(self.sc.transform(X))[0].mean(1)

    def lim(self, X):  # largest single-sensor deviation, in std units
        return np.abs(self.sc.transform(X)[:, self.raw]).max(1)

    def flags(self, X):
        a, l = self.ai(X) > self.t_ai, self.lim(X) > self.t_lim
        return (a | l, l) if COMBINED else (a, l)


def first_run(flags, n=3):
    """index of first alarm confirmed by n consecutive flags, else None"""
    c = 0
    for i, f in enumerate(flags):
        c = c + 1 if f else 0
        if c >= n:
            return i - n + 1
    return None


# ---------------------------------------------------------------- 1. CNC milling (AI4I 2020, HTW Berlin)
d = pd.read_csv(f"{D}/ai4i/ai4i.csv")
d.columns = ["Type", "Tair", "Tproc", "rpm", "torque", "wear", "fail"]
d["power"] = d.torque * d.rpm * 2 * np.pi / 60
d["dT"] = d.Tproc - d.Tair
d["strain"] = d.wear * d.torque
lim = d.Type.map({"L": 11000, "M": 12000, "H": 13000})
d["mode"] = np.select(
    [(d.dT < 8.6) & (d.rpm < 1380), (d.power < 3500) | (d.power > 9000), d.strain > lim],
    ["Heat dissipation", "Power", "Overstrain"], "Tool wear / random")
d.loc[d.fail == 0, "mode"] = "none"
raw = ["Tair", "Tproc", "rpm", "torque", "wear"]
feat = raw + ["power", "dT", "strain"]
perm = d.sample(frac=1, random_state=3)
cut = int(len(d) * 0.6)
tr, te = perm.iloc[:cut], perm.iloc[cut:]
h = tr[tr.fail == 0].sample(frac=1, random_state=1)
htr, hval = h.iloc[: len(h) // 2], h.iloc[len(h) // 2:]
res = {}
for name, cols in [("raw", raw), ("physics", feat)]:
    ck = Checks(htr[cols].values, hval[cols].values, raw_cols=list(range(5)))
    a, l = ck.flags(te[cols].values)
    f = te.fail.values == 1
    res[name] = dict(ai_det=a[f].mean(), lim_det=l[f].mean(), ai_far=a[~f].mean(), lim_far=l[~f].mean(),
                     ai_prec=f[a].mean(), lim_prec=f[l].mean() if l.any() else 0,
                     modes={m: dict(n=int((te["mode"] == m).sum()),
                                    ai=float(a[(te["mode"] == m).values].mean()),
                                    lim=float(l[(te["mode"] == m).values].mean()))
                            for m in ["Heat dissipation", "Power", "Overstrain", "Tool wear / random"]})
res["n_test"] = int(len(te)); res["n_fail"] = int(te.fail.sum())
R["milling"] = res

# ---------------------------------------------------------------- 2. Hydraulic test rig (ZeMA, Saarbruecken)
H = f"{D}/hyd"
prof = pd.read_csv(f"{H}/NewProfile.txt", sep=r"\s+", header=None,
                   names=["i", "cool", "valve", "pump", "acc", "stable"])
sig = {}
for s in ["CE", "CP", "TS3", "TS4", "FS2"]:
    sig[s] = np.loadtxt(f"{H}/{s}.txt")
def cyc_feats(M):
    t = np.arange(M.shape[1])
    slope = np.polyfit(t, M.T, 1)[0]
    return np.c_[M.mean(1), M.std(1), M.min(1), M.max(1), slope]
X = np.hstack([cyc_feats(sig[s]) for s in sig])
rawc = [i * 5 for i in range(len(sig))]  # per-sensor mean = what a limit alarm sees
healthy = ((prof.cool == 100) & (prof.valve == 100) & (prof.pump == 0)).values
hid = rng.permutation(np.where(healthy)[0])
htr, hval, hte = hid[:150], hid[150:220], hid[220:]
ck = Checks(X[htr], X[hval], raw_cols=rawc)
a, l = ck.flags(X)
res = dict(far_ai=float(a[hte].mean()), far_lim=float(l[hte].mean()), n_healthy_test=len(hte), faults={})
for comp, col, levels, ok in [("Cooler", "cool", [20, 3], 100), ("Valve", "valve", [90, 80, 73], 100),
                              ("Pump leak", "pump", [1, 2], 0)]:
    others = [c for c in ["cool", "valve", "pump"] if c != col]
    base = np.ones(len(prof), bool)
    for c in others:
        base &= (prof[c] == (0 if c == "pump" else 100)).values
    for lv in levels:
        m = base & (prof[col] == lv).values
        res["faults"][f"{comp} {lv}"] = dict(n=int(m.sum()), ai=float(a[m].mean()), lim=float(l[m].mean()))
R["hydraulic"] = res

# ---------------------------------------------------------------- 3. Chemical plant (Tennessee Eastman simulation)
T = f"{D}/tep"
def win(X, w=10):
    df = pd.DataFrame(X)
    r = df.rolling(w, min_periods=1)
    return np.c_[r.mean().values, r.std().fillna(0).values]
d00 = np.loadtxt(f"{T}/d00.dat")
d00 = d00.T if d00.shape[0] == 52 else d00
n0 = np.loadtxt(f"{T}/d00_te.dat")
ck = Checks(win(d00), win(n0), raw_cols=list(range(52)))
pre_a, pre_l = [], []
res = dict(faults={})
for k in range(1, 22):
    full = win(np.loadtxt(f"{T}/d{k:02d}_te.dat"))
    a_all, l_all = ck.flags(full)
    pre_a.append(a_all[:160]); pre_l.append(l_all[:160])
    a, l = a_all[160:], l_all[160:]  # fault active from sample 161 (8 h)
    fa, fl = first_run(a), first_run(l)
    res["faults"][k] = dict(ai=float(a.mean()), lim=float(l.mean()),
                           delay_ai_min=None if fa is None else fa * 3,
                           delay_lim_min=None if fl is None else fl * 3)
res["far_ai"] = float(np.concatenate(pre_a).mean()); res["far_lim"] = float(np.concatenate(pre_l).mean())
R["chemical"] = res

# ---------------------------------------------------------------- 4. Turbofan engine (NASA C-MAPSS FD001 simulation)
cols = ["unit", "cyc", "o1", "o2", "o3"] + [f"s{i}" for i in range(1, 22)]
tr = pd.read_csv(f"{D}/cmapss/train_FD001.txt", sep=r"\s+", header=None, names=cols)
sens = [f"s{i}" for i in [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]]
tr[sens] = tr.groupby("unit")[sens].transform(lambda s: s.rolling(5, min_periods=1).mean())
units = rng.permutation(tr.unit.unique())
fit_u, test_u = units[:70], units[70:]
hh = tr[tr.unit.isin(fit_u) & (tr.cyc <= 50)]
hv = hh.sample(frac=0.3, random_state=2)
ck = Checks(hh.drop(hv.index)[sens].values, hv[sens].values)
lead_ai, lead_lim, fa_ai, fa_lim = [], [], 0, 0
for u in test_u:
    e = tr[tr.unit == u]
    a, l = ck.flags(e[sens].values)
    life = int(e.cyc.max())
    for flags, lead, key in [(a, lead_ai, "ai"), (l, lead_lim, "lim")]:
        i = first_run(flags, 5)
        lead.append(None if i is None else life - int(e.cyc.iloc[i]))
        if i is not None and e.cyc.iloc[i] <= 50:
            if key == "ai": fa_ai += 1
            else: fa_lim += 1
e = tr[tr.unit == test_u[0]]
trace = dict(cyc=e.cyc.tolist(), ai=(ck.ai(e[sens].values) / ck.t_ai).tolist(), lim=(ck.lim(e[sens].values) / ck.t_lim).tolist())
lives = [int(tr[tr.unit == u].cyc.max()) for u in test_u]
la = [x for x in lead_ai if x is not None]; ll = [x for x in lead_lim if x is not None]
R["turbofan"] = dict(n_engines=len(test_u), warned_ai=len(la), warned_lim=len(ll),
                     lead_ai_median=float(np.median(la)), lead_lim_median=float(np.median(ll)) if ll else None,
                     lead_ai=lead_ai, lead_lim=lead_lim, lives=lives, trace=trace, early_alarm_ai=fa_ai, early_alarm_lim=fa_lim)

# ---------------------------------------------------------------- 5. Water pump loop (SKAB testbed)
S = f"{D}/skab/data"
sc = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature",
      "Thermocouple", "Voltage", "Volume Flow RateRMS"]
def roll(df):
    r = df[sc].rolling(10, min_periods=1)
    return np.c_[r.mean().values, r.std().fillna(0).values]
FREE = roll(pd.read_csv(f"{S}/anomaly-free/anomaly-free.csv", sep=";"))
tot = dict(tp_ai=0, tp_lim=0, fp_ai=0, fp_lim=0, pos=0, neg=0, ev=0, ev_ai=0, ev_lim=0, dl_ai=[], dl_lim=[])
for f in sorted(glob.glob(f"{S}/valve*/*.csv") + glob.glob(f"{S}/other/*.csv")):
    df = pd.read_csv(f, sep=";")
    y = df.anomaly.values == 1
    if not y.any() or y[:400].any():
        continue
    F = roll(df)
    ck = Checks(np.r_[FREE, F[10:250]], F[250:400], raw_cols=list(range(8)))  # reference run + commissioning
    a, l = ck.flags(F[400:]); y = y[400:]
    tot["pos"] += y.sum(); tot["neg"] += (~y).sum()
    tot["tp_ai"] += (a & y).sum(); tot["tp_lim"] += (l & y).sum()
    tot["fp_ai"] += (a & ~y).sum(); tot["fp_lim"] += (l & ~y).sum()
    tot["ev"] += 1
    s0 = np.argmax(y)
    for flags, key in [(a, "ai"), (l, "lim")]:
        i = first_run(flags[s0:], 3)
        if i is not None and y[s0 + i]:
            tot[f"ev_{key}"] += 1; tot[f"dl_{key}"].append(int(i))
R["pump"] = dict(events=tot["ev"], caught_ai=tot["ev_ai"], caught_lim=tot["ev_lim"],
                 recall_ai=tot["tp_ai"] / tot["pos"], recall_lim=tot["tp_lim"] / tot["pos"],
                 far_ai=tot["fp_ai"] / tot["neg"], far_lim=tot["fp_lim"] / tot["neg"],
                 delay_ai_s=float(np.median(tot["dl_ai"])), delay_lim_s=float(np.median(tot["dl_lim"])) if tot["dl_lim"] else None)

def conv(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    raise TypeError
json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results%s.json") % ("_comb" if COMBINED else ""), "w"), indent=1, default=conv)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("lead_ai", "lead_lim")} for k, v in R.items()},
                 indent=1, default=conv))
