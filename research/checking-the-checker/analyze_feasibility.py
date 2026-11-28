"""Summarise feasibility run 3 from the per-category JSON (development data only).

Usage: python3 analyze_feasibility.py <dir with feasibility_<category>.json> [out.md]

Prints the resolution comparison, monitor robustness, effect classes, policy outcomes by effect
class, H2 differences and the cost-grid comparison. All numbers are development-data feasibility
values, not confirmatory results. Confidence intervals are not computed here: the feasibility JSON
holds stream means, not per-stream values.
"""
import json, sys, itertools
from pathlib import Path
import numpy as np

d = Path(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else None
cats = {}
for f in sorted(d.glob("feasibility_*.json")):
    j = json.load(open(f)); cats.update(j["categories"])
L = []
def p(*a): L.append(" ".join(str(x) for x in a))
mean = lambda xs: float(np.mean([x for x in xs if x is not None])) if any(x is not None for x in xs) else float("nan")

p(f"# Feasibility run 3 summary (development data, {len(cats)} categories)\n")
p("## Resolution comparison (clean development data)\n")
p("| Category | AUROC 256 | AUROC 384 | Recall@t 256 | Recall@t 384 | Small recall 256 | Small recall 384 | ms/img 256 | ms/img 384 | bank MB 256 | bank MB 384 |")
p("|---|---|---|---|---|---|---|---|---|---|---|")
agg = {k: [] for k in ("a2", "a3", "r2", "r3", "s2", "s3")}
for c, v in cats.items():
    a, b = v["resolution"]["256"], v["resolution"]["384"]
    p(f"| {c} | {a['dev_auroc_clean']} | {b['dev_auroc_clean']} | {a['dev_recall_at_t']} | {b['dev_recall_at_t']} | "
      f"{a['small_defect_recall_at_t']} | {b['small_defect_recall_at_t']} | {a['ms_per_image_clean']} | {b['ms_per_image_clean']} | "
      f"{a['memory_bank_mb_before_subsample']} | {b['memory_bank_mb_before_subsample']} |")
    for k, x in zip(agg, (a['dev_auroc_clean'], b['dev_auroc_clean'], a['dev_recall_at_t'], b['dev_recall_at_t'],
                         a['small_defect_recall_at_t'], b['small_defect_recall_at_t'])):
        agg[k].append(x)
dr, ds = mean(agg["r3"]) - mean(agg["r2"]), mean(agg["s3"]) - mean(agg["s2"])
m3_256 = mean([v["resolution"]["256"]["monitor_robustness_clean"]["5%_random"]["M3"]["stream_false_alarm_prob"] for v in cats.values()])
m3_384 = mean([v["resolution"]["384"]["monitor_robustness_clean"]["5%_random"]["M3"]["stream_false_alarm_prob"] for v in cats.values()])
p(f"\nMeans: AUROC {mean(agg['a2']):.3f} -> {mean(agg['a3']):.3f}; recall@t {mean(agg['r2']):.3f} -> {mean(agg['r3']):.3f} "
  f"(diff {dr:+.3f}); small-defect recall {mean(agg['s2']):.3f} -> {mean(agg['s3']):.3f} (diff {ds:+.3f}); "
  f"M3 false-alarm prob at 5% prevalence {m3_256:.3f} -> {m3_384:.3f}.")
rule = (dr >= 0.05 or ds >= 0.05) and m3_384 <= m3_256 + 1e-9
p(f"Pre-set rule (>= 0.05 gain in recall or small-defect recall, no rise in M3 false alarms): **{'384 px' if rule else '256 px'}**\n")

for side in ("256", "384"):
    p(f"## Monitor robustness on clean development streams, {side} px (mean over categories)\n")
    p("| Prevalence | " + " | ".join(f"{m} P(>=1 FA)" for m in ("M1", "M2", "M3", "M4")) + " | M3 FA/1000 | M3 windows with alarm |")
    p("|---|---|---|---|---|---|---|")
    keys = list(next(iter(cats.values()))["resolution"][side]["monitor_robustness_clean"])
    for k in keys:
        row = [mean([v["resolution"][side]["monitor_robustness_clean"][k][m]["stream_false_alarm_prob"] for v in cats.values()]) for m in ("M1", "M2", "M3", "M4")]
        f1 = mean([v["resolution"][side]["monitor_robustness_clean"][k]["M3"]["false_alarms_per_1000_parts"] for v in cats.values()])
        w1 = mean([v["resolution"][side]["monitor_robustness_clean"][k]["M3"]["share_of_windows_with_alarm"] for v in cats.values()])
        p(f"| {k} | " + " | ".join(f"{x:.3f}" for x in row) + f" | {f1:.1f} | {w1:.3f} |")
    meet = {m: sum(v["resolution"][side]["monitor_robustness_clean"]["5%_random"][m]["stream_false_alarm_prob"] <= 0.05 for v in cats.values()) for m in ("M1", "M2", "M3", "M4")}
    p(f"\nCategories meeting the 5% target at 5% random prevalence: {meet}\n")

side = "384" if rule else "256"
P = {c: v["resolution"]["384"] for c, v in cats.items()}   # policies are simulated at 384 px in run 3
p(f"## Effect classes at 384 px (fixed threshold / after re-tune)\n")
from collections import Counter
cf, crt = Counter(), Counter()
for c, v in P.items():
    for k, cr in v["conditions"].items():
        if k in ("S0", "S5"): continue
        cf[cr["effect_class_fixed"]] += 1; crt[cr["effect_class_retuned"]] += 1
p(f"Fixed threshold: {dict(cf)}  \nAfter re-tune: {dict(crt)}\n")
p("## Contrast-based defect evidence (median ratio after/before, mean over categories)\n")
p("| Shift | all defects | small defects |"); p("|---|---|---|")
for k in next(iter(P.values()))["conditions"]:
    if k in ("S0", "S5"): continue
    p(f"| {k} | {mean([v['conditions'][k].get('contrast_ratio_median') for v in P.values()]):.3f} | "
      f"{mean([v['conditions'][k].get('contrast_ratio_median_small') for v in P.values()]):.3f} |")

def group(scen, cls_key, cls, rv="r90_95"):
    rows = []
    for c, v in P.items():
        for k, cr in v["conditions"].items():
            if k in ("S0", "S5"): continue
            if cr[cls_key] == cls: rows.append(cr["policies"][scen][rv])
    return rows

p("\n## Policy outcomes by effect class (reviewer 0.90/0.95, mean over category-shift pairs)\n")
pols = ("P1", "P3_M3", "P3_M1", "P4u", "P4r")
for scen, key, cls, label in (("fixed", "effect_class_fixed", "false-reject-inducing", "H1a: fixed threshold, false-reject-inducing"),
                              ("retune", "effect_class_retuned", "recall-reducing", "H1b: re-tuned, recall-reducing"),
                              ("fixed", "effect_class_fixed", "no material effect", "H2: fixed threshold, no material effect")):
    rows = group(scen, key, cls)
    p(f"### {label} (n = {len(rows)} category-shift pairs)\n")
    if not rows: p("No pairs in this class.\n"); continue
    p("| Policy | escape | false reject | hold | inspections | delay per held | post-stream reinsp. |"); p("|---|---|---|---|---|---|---|")
    for pol in pols:
        g = lambda f: mean([r[pol][f] for r in rows])
        p(f"| {pol} | {g('escape_rate'):.3f} | {g('false_reject_rate'):.3f} | {g('hold_rate'):.3f} | {g('inspection_rate'):.3f} | "
          f"{g('mean_delay_per_held'):.1f} | {g('post_stream_reinspections'):.2f} |")
    if cls == "no material effect":
        dfr = mean([r["P3_M3"]["false_reject_rate"] - r["P1"]["false_reject_rate"] for r in rows])
        drh = mean([(r["P3_M3"]["inspection_rate"] + r["P3_M3"]["hold_rate"]) - (r["P1"]["inspection_rate"] + r["P1"]["hold_rate"]) for r in rows])
        p(f"\nH2 point differences P3_M3 - P1: false reject {dfr:+.4f} (margin 0.01); review+hold {drh:+.4f} (margin 0.02). "
          "Confidence bounds need per-stream data and are not computed in feasibility.\n")

p("## Cost grid (hypothetical unit costs; reviewer 0.90/0.95)\n")
grid = list(itertools.product((20, 100, 500), (5, 10, 20), (0.5, 2, 5), (1, 3), (0, 0.01, 0.05)))
for scen, key, cls in (("fixed", "effect_class_fixed", "false-reject-inducing"), ("retune", "effect_class_retuned", "recall-reducing")):
    rows = group(scen, key, cls)
    if not rows: continue
    wins = Counter(); rel = []
    for cE, cR, cH, cI, cD in grid:
        cost = {pol: mean([cE * r[pol]["N_E"] + cR * r[pol]["N_R"] + cH * r[pol]["N_H"] + cI * r[pol]["N_I"] + cD * r[pol]["T_D"] for r in rows]) for pol in pols}
        best = min(cost, key=cost.get); wins[best] += 1
        rel.append(cost["P3_M3"] / cost["P1"] if cost["P1"] else float("nan"))
    p(f"{scen} / {cls}: lowest-cost policy across {len(grid)} grid cells: {dict(wins)}; "
      f"P3_M3 cost relative to P1: median {np.nanmedian(rel):.2f}, range {np.nanmin(rel):.2f}-{np.nanmax(rel):.2f}\n")

txt = "\n".join(L)
print(txt)
if out: open(out, "w").write(txt + "\n")
