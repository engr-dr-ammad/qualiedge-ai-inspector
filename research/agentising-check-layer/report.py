import json, os, numpy as np
A=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"results.json"))); C=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"results_comb.json")))
p=lambda x: f"{100*x:5.1f}%"
print("AI CHECK LAYER TEST  |  thresholds set for 1% false alarms on a healthy calibration set; FA = measured test-set rate")
print("-"*78)
m,mc=A["milling"]["physics"],C["milling"]["physics"]
print(f"[1] CNC milling (AI4I 2020)    test points={A['milling']['n_test']}  failures={A['milling']['n_fail']}")
print(f"    limits {p(m['lim_det'])} caught  FA {p(m['lim_far'])} | AI {p(m['ai_det'])}  FA {p(m['ai_far'])} | both {p(mc['ai_det'])}")
h=A["hydraulic"]
print(f"[2] Hydraulic rig (ZeMA)       healthy test cycles={h['n_healthy_test']}  FA {p(h['far_ai'])}")
for k,v in h["faults"].items(): print(f"    {k:13s} n={v['n']:3d}  limits {p(v['lim'])}  AI {p(v['ai'])}")
c,cc=A["chemical"],C["chemical"]; ok=[k for k in c["faults"] if k not in("3","9","15")]
f=lambda d,key: np.mean([d["faults"][k][key] for k in ok]); g=lambda d,key: np.median([d["faults"][k][key] for k in ok])
print(f"[3] Chemical plant (TEP)       21 faults, 18 observable  FA lim {p(c['far_lim'])} AI {p(c['far_ai'])} both {p(cc['far_ai'])}")
print(f"    mean detection  limits {p(f(c,'lim'))} | AI {p(f(c,'ai'))} | both {p(f(cc,'ai'))}")
print(f"    median delay    limits {g(c,'delay_lim_min'):.1f} min | AI {g(c,'delay_ai_min'):.1f} min | both {g(cc,'delay_ai_min'):.1f} min")
t,tc=A["turbofan"],C["turbofan"]
print(f"[4] Turbofan (C-MAPSS FD001)   held-out engines={t['n_engines']}")
print(f"    warned AI {t['warned_ai']}/30  median lead {t['lead_ai_median']:.0f} cycles  early false alarms {t['early_alarm_ai']}")
print(f"    warned limits {t['warned_lim']}/30  median lead {t['lead_lim_median']:.0f} cycles  early false alarms {t['early_alarm_lim']}")
s,sc=A["pump"],C["pump"]
print(f"[5] Water pump (SKAB)          anomaly events={s['events']}")
print(f"    caught limits {s['caught_lim']} FA {p(s['far_lim'])} | AI {s['caught_ai']} FA {p(s['far_ai'])} | both {sc['caught_ai']} FA {p(sc['far_ai'])}")
