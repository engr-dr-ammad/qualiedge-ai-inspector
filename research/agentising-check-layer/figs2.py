import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlesize": 8})
A = json.load(open(os.path.join(HERE, "results.json")))
C = json.load(open(os.path.join(HERE, "results_comb.json")))
OUT = os.path.join(HERE, "figures") + "/"; os.makedirs(OUT, exist_ok=True)
GREY, BLUE, DARK = "#a8a8a8", "#2f6db5", "#173a66"

# TEP: per-fault detection, three configurations (two-column figure)
c, cc = A["chemical"]["faults"], C["chemical"]["faults"]
ks = [str(k) for k in range(1, 22)]
x = np.arange(len(ks)); w = 0.27
fig, ax = plt.subplots(figsize=(7.1, 1.9))
ax.bar(x - w, [c[k]["lim"] * 100 for k in ks], w, color=GREY, label="Existing limit alarms")
ax.bar(x, [c[k]["ai"] * 100 for k in ks], w, color=BLUE, label="AI check alone")
ax.bar(x + w, [cc[k]["ai"] * 100 for k in ks], w, color=DARK, label="Limits + AI check layer")
ax.set_xticks(x); ax.set_xticklabels([f"F{k}" for k in ks])
ax.set_ylabel("Fault samples detected (%)"); ax.set_ylim(0, 105)
for k in ("3", "9", "15"):
    ax.text(int(k) - 1, 22, "hard\nto see", ha="center", fontsize=6, color="#666")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2))
fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_tep.pdf")

# Turbofan: one engine's health score + lead time across 30 engines
t = A["turbofan"]; tr = t["trace"]
fig, axs = plt.subplots(1, 2, figsize=(7.1, 1.9), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axs[0]
ax.plot(tr["cyc"], tr["ai"], color=BLUE, lw=1.2, label="AI health score")
ax.plot(tr["cyc"], tr["lim"], color=GREY, lw=1, label="Largest single-sensor deviation")
ax.axhline(1, color="#c8443a", lw=0.8, ls="--"); ax.text(40, 1.6, "alarm threshold", fontsize=6.5, color="#c8443a")
life = tr["cyc"][-1]
ax.axvline(life, color="k", lw=0.8); ax.text(life - 2, ax.get_ylim()[1] * 0.92, "failure", ha="right", fontsize=6.5)
ax.set_xlabel("Engine cycle"); ax.set_ylabel("Score / threshold")
ax.set_title("Example engine from the held-out set", loc="left")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.88))
ax = axs[1]
la = np.array(t["lead_ai"], float); L = np.array(t["lives"], float)
o = np.argsort(L)
ax.bar(np.arange(len(L)), L[o], color="#e6e6e6", label="Total life")
ax.bar(np.arange(len(L)), la[o], color=BLUE, label="Warning before failure")
ax.set_xlabel("30 held-out engines, sorted by life"); ax.set_ylabel("Cycles"); ax.set_xticks([])
ax.set_title(f"All 30 warned; median {int(np.median(la))} cycles ahead", loc="left")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_turbofan.pdf")

# Milling: detection by failure mode
m, mc = A["milling"]["physics"]["modes"], C["milling"]["physics"]["modes"]
modes = ["Power", "Overstrain", "Heat dissipation", "Tool wear / random"]
x = np.arange(len(modes)); w = 0.27
fig, ax = plt.subplots(figsize=(3.45, 1.95))
ax.bar(x - w, [m[k]["lim"] * 100 for k in modes], w, color=GREY, label="Limits")
ax.bar(x, [m[k]["ai"] * 100 for k in modes], w, color=BLUE, label="AI check")
ax.bar(x + w, [mc[k]["ai"] * 100 for k in modes], w, color=DARK, label="Limits + AI")
ax.set_xticks(x); ax.set_xticklabels([f"{lab}\n(n={m[k]['n']})" for k, lab in zip(modes, ["Power", "Overstrain", "Heat", "Wear/random"])], fontsize=6.5)
ax.set_ylabel("Failures caught (%)"); ax.set_ylim(0, 100)
ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=6.5)
fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_milling.pdf")
print("ok")
