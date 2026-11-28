"""Feasibility study for 'Checking the Checker' (paper 2), protocol draft 0.3.

Development and calibration data only. Held-out evaluation images are listed and hashed in
manifest.csv but never loaded, scored or looked at.

What this run checks (design validity, not confirmatory results):
  * whole-image preprocessing that keeps aspect ratio (resize long side, pad to square,
    padding excluded from scoring and from the memory bank)
  * a fixed, graded set of shift levels, all reported
  * defect-mask check of whether a shift removes visible defect evidence
  * full-stream false warnings for two label-free monitors
  * a policy simulator with equal review capacity for P1, P3, P4 that counts escaped
    defects, false rejections, holds and review load separately
  * all 12 categories, with weak categories identified, not removed

Outputs in OUT_DIR: manifest.csv, feasibility.json, feasibility_log.txt, environment.txt
"""
import csv, hashlib, json, os, sys, time, platform
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

DATA = Path(os.environ.get("VISA_DIR", "data/VisA"))
OUT = Path(os.environ.get("OUT_DIR", "out"))
FAKE = os.environ.get("FAKE", "0") == "1"
SEED = 20261128
SIDE = 256                     # padded square input
PAD_FILL = 127
CORESET = 0.10
PROJ_DIM = 384
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)

import torch, torchvision, faiss
from sklearn.metrics import roc_auc_score
torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))

log_lines = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)

def r3(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)

# ------------------------------------------------------------------ fixed shift levels (draft 0.3)
# All levels are reported. Brightness factors multiply pixel values; blur is a Gaussian radius in
# pixels at the 256-pixel working size; alignment is a translation (dx = dy, pixels) plus rotation (degrees).
SHIFTS = {
    "S0": ("none", None),
    "I055": ("bright", 0.55), "I070": ("bright", 0.70), "I085": ("bright", 0.85),
    "I110": ("bright", 1.10), "I125": ("bright", 1.25),
    "B05": ("blur", 0.5), "B10": ("blur", 1.0), "B15": ("blur", 1.5), "B25": ("blur", 2.5),
    "A02": ("align", (2, 0.5)), "A04": ("align", (4, 1.0)), "A08": ("align", (8, 2.0)), "A16": ("align", (16, 3.0)),
}
RAMP = ["B05", "B10", "B15", "B25"]          # S5 = gradual blur through these levels
CONDS = list(SHIFTS)

# offline effect classes, thresholds fixed in draft 0.3 before this run
FR_DELTA, RECALL_DELTA = 0.10, 0.10

# ------------------------------------------------------------------ split manifest (unchanged from draft 0.2)
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

cats = sorted(d.name for d in DATA.iterdir() if (d / "Data" / "Images").is_dir())
rows = []
for c in cats:
    base = DATA / c / "Data" / "Images"
    normals = sorted(p for p in (base / "Normal").iterdir() if p.suffix.lower() in (".jpg", ".png"))
    anoms = sorted(p for p in (base / "Anomaly").iterdir() if p.suffix.lower() in (".jpg", ".png"))
    crng = np.random.default_rng([SEED, cats.index(c)])
    nperm, aperm = crng.permutation(len(normals)), crng.permutation(len(anoms))
    n, a = len(normals), len(anoms)
    cut = [int(round(n * f)) for f in (0.60, 0.70, 0.80)]
    for rank, i in enumerate(nperm):
        part = "memory" if rank < cut[0] else "calib" if rank < cut[1] else "dev" if rank < cut[2] else "eval"
        rows.append((c, normals[i], 0, part))
    acut = int(round(a * 0.30))
    for rank, i in enumerate(aperm):
        rows.append((c, anoms[i], 1, "dev" if rank < acut else "eval"))

with open(OUT / "manifest.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["category", "relpath", "label", "partition", "sha256"])
    for c, p, lab, part in rows:
        w.writerow([c, str(p.relative_to(DATA)), lab, part, sha256(p)])
manifest_sha = sha256(OUT / "manifest.csv")
log(f"categories: {len(cats)}  images: {len(rows)}  manifest sha256: {manifest_sha}")

# ------------------------------------------------------------------ preprocessing
def load_content(p):
    """Keep aspect ratio: resize so the long side is SIDE."""
    im = Image.open(p).convert("RGB")
    w, h = im.size; s = SIDE / max(w, h)
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)

def mask_for(p, size):
    mp = p.parent.parent.parent / "Masks" / "Anomaly" / (p.stem + ".png")
    if not mp.exists():
        return None
    m = Image.open(mp).convert("L").resize(size, Image.NEAREST)
    return (np.asarray(m) > 0)

def reflect_pad(im, m):
    a = np.asarray(im)
    a = np.pad(a, ((m, m), (m, m), (0, 0)), mode="reflect")
    return Image.fromarray(a)

def apply_shift(im, cond, mask=None):
    """Shift is applied to the image content before padding, so padding never changes."""
    kind, v = SHIFTS[cond]
    if kind == "none":
        return im, mask
    if kind == "bright":
        a = np.clip(np.asarray(im, dtype=np.float32) * v, 0, 255).astype(np.uint8)
        return Image.fromarray(a), mask
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(v)), mask
    if kind == "align":
        d, ang = v; M = 32
        big = reflect_pad(im, M).rotate(ang, resample=Image.BILINEAR)
        w, h = im.size
        out = big.crop((M + d, M + d, M + d + w, M + d + h))
        if mask is not None:
            mb = np.pad(mask.astype(np.uint8) * 255, ((M, M), (M, M)), mode="constant")
            mb = Image.fromarray(mb).rotate(ang, resample=Image.NEAREST)
            mask = np.asarray(mb.crop((M + d, M + d, M + d + w, M + d + h))) > 0
        return out, mask
    raise ValueError(cond)

def to_square(im):
    w, h = im.size
    canvas = Image.new("RGB", (SIDE, SIDE), (PAD_FILL,) * 3)
    l, t = (SIDE - w) // 2, (SIDE - h) // 2
    canvas.paste(im, (l, t))
    return canvas, (l, t, l + w, t + h)

def valid_grid(box, n):
    """Patch-grid cells whose centres fall inside the content box."""
    l, t, r, b = box
    cs = (np.arange(n) + 0.5) * SIDE / n
    gx = (cs >= l) & (cs < r); gy = (cs >= t) & (cs < b)
    return (gy[:, None] & gx[None, :]).reshape(-1)

def defect_evidence(im, mask):
    """Mean absolute Laplacian inside the defect mask (grey levels)."""
    if mask is None or mask.sum() < 4:
        return None
    g = np.asarray(im.convert("L"), dtype=np.float32)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    m = mask[1:-1, 1:-1]
    return float(lap[m].mean()) if m.sum() else None

# ------------------------------------------------------------------ model
weights = None if FAKE else torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
net = torchvision.models.wide_resnet50_2(weights=weights).eval()
feats = {}
net.layer2.register_forward_hook(lambda m, i, o: feats.__setitem__("l2", o))
net.layer3.register_forward_hook(lambda m, i, o: feats.__setitem__("l3", o))
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
PROJ = torch.randn(1536, PROJ_DIM, generator=torch.Generator().manual_seed(SEED)) / PROJ_DIM ** 0.5

@torch.no_grad()
def embed(squares, boxes):
    x = torch.stack([torch.from_numpy(np.asarray(s, dtype=np.float32) / 255.).permute(2, 0, 1) for s in squares])
    net((x - MEAN) / STD)
    l2 = torch.nn.functional.avg_pool2d(feats["l2"], 3, 1, 1)
    l3 = torch.nn.functional.avg_pool2d(feats["l3"], 3, 1, 1)
    l3u = torch.nn.functional.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
    f = torch.cat([l2, l3u], 1)
    n2, n3 = f.shape[-1], feats["l3"].shape[-1]
    P = (f.permute(0, 2, 3, 1).reshape(f.shape[0], -1, 1536) @ PROJ).numpy().astype(np.float32)
    L3 = feats["l3"].permute(0, 2, 3, 1).reshape(f.shape[0], -1, feats["l3"].shape[1]).numpy()
    out = []
    for i, b in enumerate(boxes):
        v2, v3 = valid_grid(b, n2), valid_grid(b, n3)
        out.append((P[i][v2], L3[i][v3].mean(0).astype(np.float32)))
    return out

def run(contents, cond, bs=16):
    res = []
    for i in range(0, len(contents), bs):
        sq, bx = [], []
        for im in contents[i:i + bs]:
            s, b = to_square(apply_shift(im, cond)[0]); sq.append(s); bx.append(b)
        res += embed(sq, bx)
    return res

# ------------------------------------------------------------------ monitors and policies
def cusum(z, k, h, two_sided):
    sp = sn = 0.0
    for t, v in enumerate(z):
        sp = max(0.0, sp + v - k)
        if two_sided:
            sn = max(0.0, sn - v - k)
        if sp > h or sn > h:
            return t
    return None

def pick_h(ref, L, two_sided, target=0.05, k=0.5):
    for h in (4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40):
        fa = np.mean([cusum(rng.choice(ref, size=L, replace=True), k, h, two_sided) is not None for _ in range(400)])
        if fa <= target:
            return float(h), float(fa)
    return 40.0, float(fa)

REVIEWERS = {"perfect": (1.0, 1.0), "r90_95": (0.90, 0.95), "r75_90": (0.75, 0.90)}

def simulate(scores, labels, t_rej, t_band_p1, t_band_narrow, unc_delta, alarm, B, W, cap_mult, rv, prng):
    """One stream, one policy family. Returns outcome dict per policy.

    Every policy has the same total review budget B*L and the same rolling-window cap
    (cap_mult * B * W reviews in any W consecutive parts). When a policy wants to review a part but
    capacity is exhausted, the part gets the automatic decision (P1, P4) or is held (P3, only for
    parts that would otherwise be auto-rejected while a warning is active).
    """
    L = len(scores); total_cap = int(np.floor(B * L)); win_cap = max(1, int(np.floor(cap_mult * B * W)))
    sens, spec = rv
    out = {}
    for pol in ("P1", "P3", "P4u", "P4r"):
        used, recent = 0, []
        esc = fr = held = 0
        peak = 0
        for t in range(L):
            s, y = scores[t], labels[t]
            warn = alarm is not None and t >= alarm
            auto = "reject" if s > t_rej else "pass"
            if pol == "P1":
                want = t_band_p1 < s <= t_rej
            elif pol == "P3":
                want = (s > t_rej) if warn else (t_band_narrow < s <= t_rej)
                if warn and not want:
                    want = t_band_p1 < s <= t_rej
            elif pol == "P4u":
                want = abs(np.log(s) - np.log(t_rej)) < unc_delta
            else:
                want = prng.random() < B
            recent = [r for r in recent if r > t - W]
            can = used < total_cap and len(recent) < win_cap
            if want and can:
                used += 1; recent.append(t); peak = max(peak, len(recent))
                if y == 1:
                    dec = "reject" if prng.random() < sens else "pass"
                else:
                    dec = "pass" if prng.random() < spec else "reject"
            elif want and pol == "P3" and warn and s > t_rej:
                dec = "hold"
            else:
                dec = auto
            if dec == "hold":
                held += 1
            elif y == 1 and dec == "pass":
                esc += 1
            elif y == 0 and dec == "reject":
                fr += 1
        nd, ng = int(labels.sum()), int(L - labels.sum())
        out[pol] = {"escape": esc / nd if nd else None, "false_reject": fr / ng if ng else None,
                    "held": held / L, "review_rate": used / L, "peak_window": peak / W}
    return out

# ------------------------------------------------------------------ per category
result = {"protocol": "draft 0.3 feasibility", "seed": SEED, "side": SIDE, "coreset": CORESET,
          "proj_dim": PROJ_DIM, "fake": FAKE, "manifest_sha256": manifest_sha, "shift_levels": SHIFTS,
          "effect_thresholds": {"false_reject_increase": FR_DELTA, "recall_drop": RECALL_DELTA},
          "categories": {}}
t_feat, n_feat = 0.0, 0
B, W, CAP = 0.10, 50, 2.0
PREV, ONSET_FRAC, REPS = 0.05, 0.3, 200

for c in cats:
    sel = lambda part, lab: [p for cc, p, l, pt in rows if cc == c and pt == part and l == lab]
    mem_p, cal_p, devn_p, deva_p = sel("memory", 0), sel("calib", 0), sel("dev", 0), sel("dev", 1)
    log(f"\n[{c}] memory={len(mem_p)} calib={len(cal_p)} dev_norm={len(devn_p)} dev_anom={len(deva_p)}")
    t0 = time.time()
    mem = [load_content(p) for p in mem_p]
    mem_out = run(mem, "S0"); del mem
    t_feat += time.time() - t0; n_feat += len(mem_p)
    bank = np.concatenate([p for p, _ in mem_out])
    mem_glob = np.stack([g for _, g in mem_out]); del mem_out
    keep = rng.choice(len(bank), size=min(len(bank), max(1000, int(len(bank) * CORESET))), replace=False)
    index = faiss.IndexFlatL2(PROJ_DIM); index.add(np.ascontiguousarray(bank[keep])); del bank

    def score(outs):
        s = []
        for P, _ in outs:
            d, _ = index.search(np.ascontiguousarray(P), 1)
            s.append(float(np.sqrt(d[:, 0]).max()))
        return np.array(s)

    cal = [load_content(p) for p in cal_p]
    devn = [load_content(p) for p in devn_p]
    deva = [load_content(p) for p in deva_p]
    masks = [mask_for(p, im.size) for p, im in zip(deva_p, deva)]
    t0 = time.time()
    cal_out = run(cal, "S0"); n_feat += len(cal)
    S, G = {}, {}
    for cond in CONDS:
        on, oa = run(devn, cond), run(deva, cond)
        n_feat += len(devn) + len(deva)
        S[cond] = (score(on), score(oa))
        G[cond] = (np.stack([g for _, g in on]), np.stack([g for _, g in oa]) if oa else np.zeros((0, 1)))
    t_feat += time.time() - t0
    cal_s = score(cal_out); cal_g = np.stack([g for _, g in cal_out])
    t_rej = float(np.quantile(cal_s, 0.99))
    t_band_p1 = float(np.quantile(cal_s, 0.99 - B))
    t_band_narrow = float(np.quantile(cal_s, 0.99 - B / 2))
    # P4u: symmetric log-distance band around t_rej sized for review rate B on clean calib normals
    dl = np.sort(np.abs(np.log(cal_s) - np.log(t_rej)))
    unc_delta = float(dl[min(len(dl) - 1, int(np.ceil(B * len(dl))))])

    mu, sd = mem_glob.mean(0), mem_glob.std(0) + 1e-6
    gdist = lambda Gm: np.log(((Gm - mu) / sd) ** 2 @ np.ones(Gm.shape[1]) / Gm.shape[1] + 1e-9)
    rg = gdist(cal_g); gm, gs = rg.mean(), rg.std() + 1e-9
    ls = np.log(cal_s); sm, ss = ls.mean(), ls.std() + 1e-9
    L = len(devn) + int(round(PREV / (1 - PREV) * len(devn)))
    h1, fa1 = pick_h((rg - gm) / gs, L, False)
    h2, fa2 = pick_h((ls - sm) / ss, L, True)

    cres = {"n": {"memory": len(mem_p), "calib": len(cal_p), "dev_norm": len(devn_p), "dev_anom": len(deva_p)},
            "t_reject_q99": r3(t_rej), "stream_len": L,
            "monitors": {"M1_descriptor": {"k": 0.5, "h": h1, "calib_bootstrap_fa": r3(fa1), "two_sided": False},
                         "M2_score": {"k": 0.5, "h": h2, "calib_bootstrap_fa": r3(fa2), "two_sided": True}},
            "masks_found": int(sum(m is not None for m in masks)), "conditions": {}}
    y = np.r_[np.zeros(len(devn)), np.ones(len(deva))]
    cres["dev_auroc_clean"] = r3(roc_auc_score(y, np.r_[S["S0"][0], S["S0"][1]])) if len(deva) else None
    cres["weak_category"] = bool(cres["dev_auroc_clean"] is not None and cres["dev_auroc_clean"] < 0.85)
    fr0 = float((S["S0"][0] > t_rej).mean()); rec0 = float((S["S0"][1] > t_rej).mean())
    ev0 = [defect_evidence(im, m) for im, m in zip(deva, masks)]

    for cond in CONDS + ["S5"]:
        cr = {}
        if cond != "S5":
            sn, sa = S[cond]
            fr, rec = float((sn > t_rej).mean()), float((sa > t_rej).mean())
            cr.update({"dev_false_reject_at_t": r3(fr), "dev_recall_at_t": r3(rec),
                       "dev_auroc": r3(roc_auc_score(y, np.r_[sn, sa])),
                       "effect_class": ("false-reject-inducing" if fr - fr0 >= FR_DELTA else
                                        "recall-reducing" if rec0 - rec >= RECALL_DELTA else "no material effect")
                       if cond != "S0" else "reference"})
            # defect-evidence check on masks
            ratios = []
            for im, m, e0 in zip(deva, masks, ev0):
                if e0 is None or e0 <= 0:
                    continue
                im2, m2 = apply_shift(im, cond, m)
                e1 = defect_evidence(im2, m2)
                if e1 is not None:
                    ratios.append(e1 / e0)
            cr["mask_evidence_ratio_median"] = r3(np.median(ratios)) if ratios else None
            cr["mask_evidence_lost_share"] = r3(np.mean(np.array(ratios) < 0.5)) if ratios else None
        else:
            cr["note"] = "S5 is a stream-level ramp through blur levels B05..B25; image-level fields not applicable"

        # streams
        m1 = {"alarm": 0, "false_full_stream": 0, "delays": []}
        m2 = {"alarm": 0, "false_full_stream": 0, "delays": []}
        pol_acc = {rvn: {} for rvn in REVIEWERS}
        nd_stream = L - len(devn)
        for rep in range(REPS):
            prng = np.random.default_rng([SEED, cats.index(c), CONDS.index(cond) if cond in CONDS else 99, rep])
            on = prng.permutation(len(devn)); oa = prng.choice(len(deva), size=min(nd_stream, len(deva)), replace=False)
            items = [(0, i) for i in on] + [(1, j) for j in oa]
            items = [items[i] for i in prng.permutation(len(items))]
            onset = int(ONSET_FRAC * len(items))
            sc, gz, lab = [], [], []
            for t, (yy, idx) in enumerate(items):
                if cond == "S0" or t < onset:
                    cc_ = "S0"
                elif cond == "S5":
                    q = min(3, (t - onset) * 4 // max(1, len(items) - onset)); cc_ = RAMP[q]
                else:
                    cc_ = cond
                s_ = S[cc_][yy][idx]; g_ = G[cc_][yy][idx]
                sc.append(s_); gz.append((gdist(g_[None])[0] - gm) / gs); lab.append(yy)
            sc, gz, lab = np.array(sc), np.array(gz), np.array(lab)
            a1 = cusum(gz, 0.5, h1, False); a2 = cusum((np.log(sc) - sm) / ss, 0.5, h2, True)
            for mon, a in ((m1, a1), (m2, a2)):
                if a is None:
                    continue
                if cond == "S0":
                    mon["false_full_stream"] += 1
                elif a < onset:
                    mon["false_full_stream"] += 1
                else:
                    mon["alarm"] += 1; mon["delays"].append(a - onset)
            for rvn, rv in REVIEWERS.items():
                for mon_name, a in (("M1", a1), ("M2", a2)):
                    o = simulate(sc, lab, t_rej, t_band_p1, t_band_narrow, unc_delta, a, B, W, CAP, rv,
                                 np.random.default_rng([SEED, rep, 7]))
                    for pol, d in o.items():
                        key = pol if pol != "P3" else f"P3_{mon_name}"
                        if pol != "P3" and mon_name == "M2":
                            continue
                        acc = pol_acc[rvn].setdefault(key, {k: [] for k in d})
                        for k, v in d.items():
                            if v is not None:
                                acc[k].append(v)
        for name, mon in (("M1", m1), ("M2", m2)):
            cr[name] = {"false_warning_rate" + ("_full_stream" if cond == "S0" else "_before_onset"): r3(mon["false_full_stream"] / REPS),
                        "detected_after_onset_rate": None if cond == "S0" else r3(mon["alarm"] / REPS),
                        "median_delay_images": r3(np.median(mon["delays"])) if mon["delays"] else None}
        cr["policies"] = {rvn: {pol: {k: r3(np.mean(v)) if v else None for k, v in d.items()}
                                for pol, d in acc_.items()} for rvn, acc_ in pol_acc.items()}
        cres["conditions"][cond] = cr

    result["categories"][c] = cres
    log(f"  dev AUROC={cres['dev_auroc_clean']}  weak={cres['weak_category']}  t_rej={cres['t_reject_q99']}  "
        f"L={L}  h1={h1} h2={h2}  masks={cres['masks_found']}/{len(deva)}")
    for cond in CONDS + ["S5"]:
        cr = cres["conditions"][cond]
        p = cr["policies"]["r90_95"]
        fa_key = "false_warning_rate_full_stream" if cond == "S0" else "false_warning_rate_before_onset"
        log(f"  {cond:4s} FR={cr.get('dev_false_reject_at_t')} rec={cr.get('dev_recall_at_t')} "
            f"{cr.get('effect_class', '-')[:22]:22s} maskLost={cr.get('mask_evidence_lost_share')} | "
            f"M1 fa={cr['M1'][fa_key]} det={cr['M1']['detected_after_onset_rate']} d={cr['M1']['median_delay_images']} | "
            f"M2 fa={cr['M2'][fa_key]} det={cr['M2']['detected_after_onset_rate']} d={cr['M2']['median_delay_images']} | "
            f"esc P1={p['P1']['escape']} P3={p['P3_M1']['escape']} P4u={p['P4u']['escape']} | "
            f"FR P1={p['P1']['false_reject']} P3={p['P3_M1']['false_reject']} held={p['P3_M1']['held']} "
            f"rev P1={p['P1']['review_rate']} P3={p['P3_M1']['review_rate']}")

result["timing"] = {"images_embedded": n_feat, "seconds": round(t_feat, 1),
                    "ms_per_image": round(1000 * t_feat / max(1, n_feat), 1),
                    "machine": platform.platform(), "cpu_count": os.cpu_count(),
                    "note": "GitHub-hosted runner CPU, includes resize, shift and feature extraction; not an edge device"}
log(f"\nembedding: {result['timing']['ms_per_image']} ms/image on {os.cpu_count()} CPUs")
json.dump(result, open(OUT / "feasibility.json", "w"), indent=1)
open(OUT / "feasibility_log.txt", "w").write("\n".join(log_lines) + "\n")
import importlib.metadata as md
env = [f"python {sys.version.split()[0]}"] + [f"{p} {md.version(p)}" for p in
       ("torch", "torchvision", "faiss-cpu", "numpy", "scikit-learn", "pillow")]
open(OUT / "environment.txt", "w").write("\n".join(env) + "\n")
# print the compact JSON to the job log, because artifacts cannot always be downloaded
# chunked, because GitHub truncates very long log lines
blob = json.dumps(result, separators=(",", ":"))
print("===FEASIBILITY_JSON_BEGIN===")
for i in range(0, len(blob), 4000):
    print("JSON|" + blob[i:i + 4000])
print("===FEASIBILITY_JSON_END===")
