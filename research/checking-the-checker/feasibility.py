"""Feasibility study for 'Checking the Checker' (paper 2), protocol draft 0.4 (feasibility run 3).

Development and calibration data only. Held-out evaluation images are listed and hashed in the
manifest but never loaded, scored or looked at.

Run 3 checks:
  * 256 px vs 384 px long-side input on identical development images (AUROC, recall at the
    1% false-rejection threshold, small-defect recall, monitor false warnings, time, memory)
  * fixed-threshold scenario (control) and a pre-specified threshold re-tune scenario (H1b)
  * a hold queue with explicit reinspection (shared finite capacity, accuracy, delay, queue limit,
    final disposition of every held part, including after the stream ends)
  * window-median monitors (M3 descriptor, M4 score) next to per-image M1 and M2
  * monitor robustness at 0, 1, 5, 10, 20% defect prevalence, random and clustered
  * a contrast-based defect-evidence measure, with a brightness control
  * all outcomes counted separately (escapes, false rejections, holds, inspections, delay)

Set CATEGORY to run one category (used by the parallel workflow); default runs all.
"""
import csv, hashlib, json, os, sys, time, platform, resource
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

DATA = Path(os.environ.get("VISA_DIR", "data/VisA"))
OUT = Path(os.environ.get("OUT_DIR", "out"))
FAKE = os.environ.get("FAKE", "0") == "1"
ONLY = os.environ.get("CATEGORY", "")
REPS = int(os.environ.get("REPS", "200"))
SEED = 20261128
SIDES = (256, 384)
PRIMARY = 384
PAD_FILL = 127
CORESET = 0.10
PROJ_DIM = 384
OUT.mkdir(parents=True, exist_ok=True)

import torch, torchvision, faiss
from sklearn.metrics import roc_auc_score
torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))

log_lines = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); log_lines.append(s)

def r4(x):
    if x is None: return None
    x = float(x)
    return round(x, 4) if np.isfinite(x) else None

def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

# ------------------------------------------------------------------ fixed design constants (draft 0.4)
SHIFTS = {
    "S0": ("none", None),
    "I055": ("bright", 0.55), "I070": ("bright", 0.70), "I085": ("bright", 0.85),
    "I110": ("bright", 1.10), "I125": ("bright", 1.25),
    "B05": ("blur", 0.5), "B10": ("blur", 1.0), "B15": ("blur", 1.5), "B25": ("blur", 2.5),
    "A02": ("align", (2, 0.5)), "A04": ("align", (4, 1.0)), "A08": ("align", (8, 2.0)), "A16": ("align", (16, 3.0)),
}
CONDS = list(SHIFTS)
RAMP = ["B05", "B10", "B15", "B25"]
FR_DELTA = RECALL_DELTA = 0.10
B, W, CAP = 0.10, 50, 2.0          # review budget share, window, short-term cap multiplier
QMAX = 10                          # hold-queue limit (parts)
RETUNE_DELAY = 10                  # parts after onset before the operator re-tunes the threshold
PREV, ONSET_FRAC = 0.05, 0.3
WIN = 10                           # window length for M3/M4
RESET_WINDOWS = 3                  # consecutive in-control windows to clear an M3/M4 warning
PREVALENCES = (0.0, 0.01, 0.05, 0.10, 0.20)
REVIEWERS = {"perfect": (1.0, 1.0), "r90_95": (0.90, 0.95), "r75_90": (0.75, 0.90)}
MONITORS = ("M1", "M2", "M3", "M4")

# ------------------------------------------------------------------ manifest (unchanged split)
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

cats_all = sorted(d.name for d in DATA.iterdir() if (d / "Data" / "Images").is_dir())
cats = [c for c in cats_all if not ONLY or c == ONLY]
rows = []
for c in cats:
    base = DATA / c / "Data" / "Images"
    normals = sorted(p for p in (base / "Normal").iterdir() if p.suffix.lower() in (".jpg", ".png"))
    anoms = sorted(p for p in (base / "Anomaly").iterdir() if p.suffix.lower() in (".jpg", ".png"))
    crng = np.random.default_rng([SEED, cats_all.index(c)])
    nperm, aperm = crng.permutation(len(normals)), crng.permutation(len(anoms))
    n, a = len(normals), len(anoms)
    cut = [int(round(n * f)) for f in (0.60, 0.70, 0.80)]
    for rank, i in enumerate(nperm):
        part = "memory" if rank < cut[0] else "calib" if rank < cut[1] else "dev" if rank < cut[2] else "eval"
        rows.append((c, normals[i], 0, part))
    acut = int(round(a * 0.30))
    for rank, i in enumerate(aperm):
        rows.append((c, anoms[i], 1, "dev" if rank < acut else "eval"))
mname = f"manifest_{ONLY}.csv" if ONLY else "manifest.csv"
with open(OUT / mname, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["category", "relpath", "label", "partition", "sha256"])
    for c, p, lab, part in rows:
        w.writerow([c, str(p.relative_to(DATA)), lab, part, sha256(p)])
log(f"categories: {cats}  images: {len(rows)}  {mname} sha256: {sha256(OUT / mname)}")

# ------------------------------------------------------------------ preprocessing and shifts
def load_content(p, side):
    im = Image.open(p).convert("RGB"); w, h = im.size; s = side / max(w, h)
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)

def load_mask(p, size):
    mp = p.parent.parent.parent / "Masks" / "Anomaly" / (p.stem + ".png")
    if not mp.exists(): return None
    return np.asarray(Image.open(mp).convert("L").resize(size, Image.NEAREST)) > 0

def apply_shift(im, cond, mask=None, side=256):
    kind, v = SHIFTS[cond]
    sc = side / 256.0                  # levels are defined at 256 px and scaled with resolution
    if kind == "none": return im, mask
    if kind == "bright":
        return Image.fromarray(np.clip(np.asarray(im, dtype=np.float32) * v, 0, 255).astype(np.uint8)), mask
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(v * sc)), mask
    d, ang = v; d = int(round(d * sc)); M = int(32 * sc)
    a = np.pad(np.asarray(im), ((M, M), (M, M), (0, 0)), mode="reflect")
    big = Image.fromarray(a).rotate(ang, resample=Image.BILINEAR); w, h = im.size
    out = big.crop((M + d, M + d, M + d + w, M + d + h))
    if mask is not None:
        mb = Image.fromarray(np.pad(mask.astype(np.uint8) * 255, ((M, M), (M, M)))).rotate(ang, resample=Image.NEAREST)
        mask = np.asarray(mb.crop((M + d, M + d, M + d + w, M + d + h))) > 0
    return out, mask

def to_square(im, side):
    w, h = im.size; canvas = Image.new("RGB", (side, side), (PAD_FILL,) * 3)
    l, t = (side - w) // 2, (side - h) // 2; canvas.paste(im, (l, t))
    return canvas, (l, t, l + w, t + h)

def valid_grid(box, n, side):
    l, t, r, b = box; cs = (np.arange(n) + 0.5) * side / n
    gx = (cs >= l) & (cs < r); gy = (cs >= t) & (cs < b)
    return (gy[:, None] & gx[None, :]).reshape(-1)

def dilate(m, r):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out

def contrast_evidence(im, mask, ring_px):
    """|mean(defect) - mean(ring)| / (std(ring) + 1) on grey levels; ring = dilated mask minus mask."""
    if mask is None or mask.sum() < 4: return None
    g = np.asarray(im.convert("L"), dtype=np.float32)
    ring = dilate(mask, ring_px) & ~mask
    if ring.sum() < 8: return None
    return float(abs(g[mask].mean() - g[ring].mean()) / (g[ring].std() + 1.0))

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
def embed(squares, boxes, side):
    x = torch.stack([torch.from_numpy(np.asarray(s, dtype=np.float32) / 255.).permute(2, 0, 1) for s in squares])
    net((x - MEAN) / STD)
    l2 = torch.nn.functional.avg_pool2d(feats["l2"], 3, 1, 1)
    l3 = torch.nn.functional.avg_pool2d(feats["l3"], 3, 1, 1)
    f = torch.cat([l2, torch.nn.functional.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)], 1)
    n2, n3 = f.shape[-1], feats["l3"].shape[-1]
    P = (f.permute(0, 2, 3, 1).reshape(f.shape[0], -1, 1536) @ PROJ).numpy().astype(np.float32)
    L3 = feats["l3"].permute(0, 2, 3, 1).reshape(f.shape[0], -1, feats["l3"].shape[1]).numpy()
    return [(P[i][valid_grid(b, n2, side)], L3[i][valid_grid(b, n3, side)].mean(0).astype(np.float32))
            for i, b in enumerate(boxes)]

def run(contents, cond, side, bs=8):
    res = []
    for i in range(0, len(contents), bs):
        sq, bx = [], []
        for im in contents[i:i + bs]:
            s, b = to_square(apply_shift(im, cond, side=side)[0], side); sq.append(s); bx.append(b)
        res += embed(sq, bx, side)
    return res

# ------------------------------------------------------------------ monitors
def cusum_path(z, k, h, two_sided):
    """Alarm indices with restart after each alarm."""
    sp = sn = 0.0; alarms = []
    for t, v in enumerate(z):
        sp = max(0.0, sp + v - k)
        if two_sided: sn = max(0.0, sn - v - k)
        if sp > h or sn > h:
            alarms.append(t); sp = sn = 0.0
    return alarms

def window_medians(z):
    n = len(z) // WIN
    return np.array([np.median(z[i * WIN:(i + 1) * WIN]) for i in range(n)])

class Monitor:
    """M1/M2 per image; M3/M4 non-overlapping window medians. Calibrated on clean calibration normals:
    h is the smallest grid value giving a stream-level false-alarm probability <= 5% on bootstrapped
    clean streams of the actual stream length."""
    def __init__(self, name, ref, L, rng):
        self.name, self.two = name, name in ("M2", "M4")
        self.windowed = name in ("M3", "M4")
        self.ref = ref
        if self.windowed:
            meds = np.concatenate([window_medians(rng.choice(ref, size=WIN * 50, replace=True)) for _ in range(40)])
            self.wm, self.ws = meds.mean(), meds.std() + 1e-9
        self.h = self._pick_h(L, rng)

    def series(self, z):
        return (window_medians(z) - self.wm) / self.ws if self.windowed else z

    def to_time(self, idx):
        return (idx + 1) * WIN - 1 if self.windowed else idx

    def _pick_h(self, L, rng, target=0.05):
        fa = 1.0
        for h in (3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60):
            fa = np.mean([len(cusum_path(self.series(rng.choice(self.ref, size=L, replace=True)), 0.5, h, self.two)) > 0
                          for _ in range(400)])
            if fa <= target:
                self.calib_fa = float(fa); return float(h)
        self.calib_fa = float(fa); return 60.0

    def alarms(self, z):
        return [self.to_time(i) for i in cusum_path(self.series(z), 0.5, self.h, self.two)]

    def warning_mask(self, z, L):
        """Active warning per part. M3/M4: cleared after RESET_WINDOWS consecutive windows with
        |standardised median| < 0.5, then the CUSUM restarts. M1/M2: latched after the first alarm."""
        warn = np.zeros(L, bool); al = self.alarms(z)
        if not al: return warn
        first = al[0]
        if not self.windowed:
            warn[first + 1:] = True; return warn
        s = self.series(z); ok = 0; active_from = first + 1
        for wi in range((first + 1) // WIN, len(s)):
            ok = ok + 1 if abs(s[wi]) < 0.5 else 0
            if ok >= RESET_WINDOWS:
                warn[active_from:(wi + 1) * WIN] = True; active_from = None
                rest = [a for a in self.alarms(z[(wi + 1) * WIN:])]
                if rest:
                    warn[(wi + 1) * WIN + rest[0] + 1:] = True
                break
        if active_from is not None: warn[active_from:] = True
        return warn

# ------------------------------------------------------------------ policy simulator with hold queue
def simulate(scores, labels, thr, band_p1, band_narrow, unc_delta, warn, contested, rv, prng):
    """thr[t]: threshold in force at part t. contested[t]: part whose decision P3 escalates during a
    warning. Shared human capacity for live review and reinspection: total B*L, at most CAP*B*W in
    any W parts; live reviews first, then one held part per step (FIFO). Held parts left at the end
    are reinspected after the stream (post-stream inspections, delay counted). Queue limit QMAX:
    beyond it the automatic decision applies. Reinspection accuracy = reviewer accuracy."""
    L = len(scores); total_cap = int(np.floor(B * L)); win_cap = max(1, int(np.floor(CAP * B * W)))
    sens, spec = rv; out = {}
    def human(y):
        return ("reject" if prng.random() < sens else "pass") if y == 1 else ("pass" if prng.random() < spec else "reject")
    for pol in ("P1", "P3", "P4u", "P4r"):
        used = 0; recent = []; queue = []
        cnt = {"N_E": 0, "N_R": 0, "N_H": 0, "N_I": 0, "T_D": 0}; maxq = 0
        def final(y, dec):
            if y == 1 and dec == "pass": cnt["N_E"] += 1
            if y == 0 and dec == "reject": cnt["N_R"] += 1
        for t in range(L):
            s, y, th = scores[t], labels[t], thr[t]
            recent = [r for r in recent if r > t - W]
            auto = "reject" if s > th else "pass"
            if pol == "P1": want = th * band_p1 < s <= th
            elif pol == "P3":
                want = (contested[t] or (th * band_p1 < s <= th)) if warn[t] else (th * band_narrow < s <= th)
            elif pol == "P4u": want = abs(np.log(s) - np.log(th)) < unc_delta
            else: want = prng.random() < B
            can = used < total_cap and len(recent) < win_cap
            if want and can:
                used += 1; cnt["N_I"] += 1; recent.append(t); final(y, human(y))
            elif want and pol == "P3" and warn[t] and contested[t] and len(queue) < QMAX:
                queue.append((t, y)); cnt["N_H"] += 1; maxq = max(maxq, len(queue))
            else:
                final(y, auto)
            if queue and used < total_cap and len(recent) < win_cap:
                t0, y0 = queue.pop(0); used += 1; cnt["N_I"] += 1; recent.append(t); cnt["T_D"] += t - t0; final(y0, human(y0))
        post = len(queue)
        for j, (t0, y0) in enumerate(queue):
            cnt["N_I"] += 1; cnt["T_D"] += (L - t0) + j; final(y0, human(y0))
        cnt.update({"post_stream_reinspections": post, "max_queue": maxq,
                    "N_def": int(labels.sum()), "N_good": int(L - labels.sum()), "L": L})
        out[pol] = cnt
    return out

# ------------------------------------------------------------------ per category
result = {"protocol": "draft 0.4 feasibility (run 3)", "seed": SEED, "sides": SIDES, "primary_side": PRIMARY,
          "design": {"B": B, "W": W, "cap": CAP, "qmax": QMAX, "retune_delay": RETUNE_DELAY, "prev": PREV,
                     "onset_frac": ONSET_FRAC, "win": WIN, "reset_windows": RESET_WINDOWS, "reps": REPS},
          "categories": {}}

for c in cats:
    rng = np.random.default_rng([SEED, cats_all.index(c), 3])
    sel = lambda part, lab: [p for cc, p, l, pt in rows if cc == c and pt == part and l == lab]
    mem_p, cal_p, devn_p, deva_p = sel("memory", 0), sel("calib", 0), sel("dev", 0), sel("dev", 1)
    log(f"\n[{c}] memory={len(mem_p)} calib={len(cal_p)} dev_norm={len(devn_p)} dev_anom={len(deva_p)}")
    cres = {"n": {"memory": len(mem_p), "calib": len(cal_p), "dev_norm": len(devn_p), "dev_anom": len(deva_p)},
            "resolution": {}}
    Lstream = len(devn_p) + int(round(PREV / (1 - PREV) * len(devn_p)))

    for side in SIDES:
        t_start = time.time()
        mem = [load_content(p, side) for p in mem_p]
        mo = run(mem, "S0", side); del mem
        bank = np.concatenate([p for p, _ in mo]); mem_glob = np.stack([g for _, g in mo]); del mo
        bank_mb = bank.nbytes / 2 ** 20
        keep = rng.choice(len(bank), size=min(len(bank), max(1000, int(len(bank) * CORESET))), replace=False)
        index = faiss.IndexFlatL2(PROJ_DIM); index.add(np.ascontiguousarray(bank[keep])); del bank
        def score(outs):
            return np.array([float(np.sqrt(index.search(np.ascontiguousarray(P), 1)[0][:, 0]).max()) for P, _ in outs])
        cal = [load_content(p, side) for p in cal_p]
        devn = [load_content(p, side) for p in devn_p]
        deva = [load_content(p, side) for p in deva_p]
        masks = [load_mask(p, im.size) for p, im in zip(deva_p, deva)]
        t0 = time.time()
        co = run(cal, "S0", side); on0 = run(devn, "S0", side); oa0 = run(deva, "S0", side)
        cal_s, cal_g = score(co), np.stack([g for _, g in co])
        sn0, sa0 = score(on0), score(oa0)
        clean_ms = 1000 * (time.time() - t0) / (len(cal) + len(devn) + len(deva))
        t_rej = float(np.quantile(cal_s, 0.99))
        mu, sd = mem_glob.mean(0), mem_glob.std(0) + 1e-6
        gdist = lambda Gm: np.log(((Gm - mu) / sd) ** 2 @ np.ones(Gm.shape[1]) / Gm.shape[1] + 1e-9)
        rg = gdist(cal_g); gm, gs = rg.mean(), rg.std() + 1e-9
        ls = np.log(cal_s); sm, ss = ls.mean(), ls.std() + 1e-9
        zg_ref, zs_ref = (rg - gm) / gs, (ls - sm) / ss
        mons = {m: Monitor(m, zg_ref if m in ("M1", "M3") else zs_ref, Lstream, rng) for m in MONITORS}
        y = np.r_[np.zeros(len(sn0)), np.ones(len(sa0))]
        areas = np.array([m.mean() if m is not None else np.nan for m in masks])
        small = (areas <= np.nanquantile(areas, 1 / 3)) if np.isfinite(areas).any() else np.zeros(len(sa0), bool)
        R = {"t_reject_q99": r4(t_rej), "dev_auroc_clean": r4(roc_auc_score(y, np.r_[sn0, sa0])),
             "dev_recall_at_t": r4((sa0 > t_rej).mean()), "dev_false_reject_at_t": r4((sn0 > t_rej).mean()),
             "small_defect_recall_at_t": r4((sa0[small] > t_rej).mean()) if small.any() else None,
             "small_defect_rule": "lowest tercile of mask area share within category",
             "ms_per_image_clean": r4(clean_ms), "memory_bank_mb_before_subsample": r4(bank_mb),
             "peak_rss_mb_so_far": r4(rss_mb()),
             "monitor_h": {m: mons[m].h for m in MONITORS}, "monitor_calib_fa": {m: r4(mons[m].calib_fa) for m in MONITORS}}
        R["weak_category"] = bool(R["dev_auroc_clean"] < 0.85)

        # ---- monitor robustness on clean development streams: prevalence x pattern
        zg_n = (gdist(np.stack([g for _, g in on0])) - gm) / gs; zs_n = (np.log(sn0) - sm) / ss
        zg_a = (gdist(np.stack([g for _, g in oa0])) - gm) / gs; zs_a = (np.log(sa0) - sm) / ss
        rob = {}
        for prev in PREVALENCES:
            for pattern in ("random", "clustered"):
                if prev == 0 and pattern == "clustered": continue
                nd = min(len(deva), int(round(prev / (1 - prev) * len(devn)))) if prev > 0 else 0
                acc = {m: {"stream_fa": 0, "alarms": 0, "parts": 0, "win_alarm": 0, "wins": 0} for m in MONITORS}
                for rep in range(REPS):
                    pr = np.random.default_rng([SEED, cats_all.index(c), side, int(prev * 100), rep, int(pattern == "clustered")])
                    on = pr.permutation(len(devn)); oa = pr.choice(len(deva), size=nd, replace=False)
                    if pattern == "random":
                        order = pr.permutation(len(on) + nd)
                        seq = [(0, on[o]) if o < len(on) else (1, oa[o - len(on)]) for o in order]
                    else:
                        pos = int(pr.integers(0, len(on) + 1))
                        seq = [(0, i) for i in on[:pos]] + [(1, j) for j in oa] + [(0, i) for i in on[pos:]]
                    zg = np.array([zg_a[j] if l else zg_n[j] for l, j in seq])
                    zs = np.array([zs_a[j] if l else zs_n[j] for l, j in seq])
                    for m in MONITORS:
                        al = mons[m].alarms(zg if m in ("M1", "M3") else zs)
                        a = acc[m]; a["stream_fa"] += bool(al); a["alarms"] += len(al); a["parts"] += len(seq)
                        a["wins"] += len(seq) // WIN; a["win_alarm"] += len({t // WIN for t in al})
                rob[f"{int(round(prev * 100))}%_{pattern}"] = {
                    m: {"stream_false_alarm_prob": r4(v["stream_fa"] / REPS),
                        "false_alarms_per_1000_parts": r4(1000 * v["alarms"] / max(1, v["parts"])),
                        "share_of_windows_with_alarm": r4(v["win_alarm"] / max(1, v["wins"]))} for m, v in acc.items()}
        R["monitor_robustness_clean"] = rob

        if side != PRIMARY:
            R["seconds_total"] = r4(time.time() - t_start)
            cres["resolution"][str(side)] = R
            log(f"  {side}px: AUROC={R['dev_auroc_clean']} recall@t={R['dev_recall_at_t']} small={R['small_defect_recall_at_t']} "
                f"ms/img={R['ms_per_image_clean']} bankMB={R['memory_bank_mb_before_subsample']} rssMB={R['peak_rss_mb_so_far']} h={R['monitor_h']}")
            for k, v in rob.items():
                log(f"    robustness {k:13s} " + " ".join(f"{m}: p={v[m]['stream_false_alarm_prob']} /1000={v[m]['false_alarms_per_1000_parts']} win={v[m]['share_of_windows_with_alarm']}" for m in MONITORS))
            continue

        # ---- primary resolution: shifts, evidence, re-tune thresholds, streams and policies
        S = {"S0": (sn0, sa0)}; G = {"S0": (np.stack([g for _, g in on0]), np.stack([g for _, g in oa0]))}
        cal_shift_s = {"S0": cal_s}
        for cond in CONDS[1:]:
            on, oa, oc = run(devn, cond, side), run(deva, cond, side), run(cal, cond, side)
            S[cond] = (score(on), score(oa)); G[cond] = (np.stack([g for _, g in on]), np.stack([g for _, g in oa]))
            cal_shift_s[cond] = score(oc)
        ring = max(3, int(round(5 * side / 256)))
        ev0 = [contrast_evidence(im, m, ring) for im, m in zip(deva, masks)]
        band_p1 = float(np.quantile(cal_s, 0.99 - B)) / t_rej
        band_narrow = float(np.quantile(cal_s, 0.99 - B / 2)) / t_rej
        dl = np.sort(np.abs(np.log(cal_s) - np.log(t_rej))); unc_delta = float(dl[min(len(dl) - 1, int(np.ceil(B * len(dl))))])
        fr0, rec0 = float((sn0 > t_rej).mean()), float((sa0 > t_rej).mean())
        R["conditions"] = {}
        for cond in CONDS + ["S5"]:
            cr = {}
            if cond != "S5":
                sn, sa = S[cond]; t_new = max(t_rej, float(np.quantile(cal_shift_s[cond], 0.99)))
                fr, rec = float((sn > t_rej).mean()), float((sa > t_rej).mean())
                fr_rt, rec_rt = float((sn > t_new).mean()), float((sa > t_new).mean())
                cr.update({"false_reject_at_t": r4(fr), "recall_at_t": r4(rec), "auroc": r4(roc_auc_score(y, np.r_[sn, sa])),
                           "retuned_threshold": r4(t_new), "false_reject_at_retuned": r4(fr_rt), "recall_at_retuned": r4(rec_rt),
                           "small_recall_at_retuned": r4((sa[small] > t_new).mean()) if small.any() else None})
                if cond != "S0":
                    cr["effect_class_fixed"] = ("false-reject-inducing" if fr - fr0 >= FR_DELTA else
                                                "recall-reducing" if rec0 - rec >= RECALL_DELTA else "no material effect")
                    cr["effect_class_retuned"] = ("recall-reducing" if rec0 - rec_rt >= RECALL_DELTA else
                                                  "false-reject-inducing" if fr_rt - fr0 >= FR_DELTA else "no material effect")
                ratios, ratios_small = [], []
                for im, m, e0, smf in zip(deva, masks, ev0, small):
                    if not e0: continue
                    im2, m2 = apply_shift(im, cond, m, side); e1 = contrast_evidence(im2, m2, ring)
                    if e1 is not None:
                        ratios.append(e1 / e0)
                        if smf: ratios_small.append(e1 / e0)
                if ratios:
                    ra = np.array(ratios)
                    cr["contrast_ratio_median"] = r4(np.median(ra)); cr["contrast_lost_share"] = r4((ra < 0.5).mean())
                    cr["contrast_ratio_median_small"] = r4(np.median(ratios_small)) if ratios_small else None
            else:
                cr["note"] = "stream-level blur ramp; image-level fields not applicable; re-tune uses B05 calibration (first ramp segment)"
                t_new = max(t_rej, float(np.quantile(cal_shift_s["B05"], 0.99)))
            acc = {}; mon_acc = {m: {"pre_fa": 0, "det": 0, "delays": []} for m in MONITORS}
            nd = Lstream - len(devn)
            for rep in range(REPS):
                pr = np.random.default_rng([SEED, cats_all.index(c), CONDS.index(cond) if cond in CONDS else 99, rep])
                on = pr.permutation(len(devn)); oa = pr.choice(len(deva), size=min(nd, len(deva)), replace=False)
                items = [(0, i) for i in on] + [(1, j) for j in oa]; items = [items[i] for i in pr.permutation(len(items))]
                L = len(items); onset = int(ONSET_FRAC * L)
                sc = np.zeros(L); lab = np.zeros(L, int); zg = np.zeros(L); zs = np.zeros(L)
                for t, (yy, idx) in enumerate(items):
                    if cond == "S0" or t < onset: cc_ = "S0"
                    elif cond == "S5": cc_ = RAMP[min(3, (t - onset) * 4 // max(1, L - onset))]
                    else: cc_ = cond
                    sc[t] = S[cc_][yy][idx]; lab[t] = yy
                    zg[t] = (gdist(G[cc_][yy][idx][None])[0] - gm) / gs; zs[t] = (np.log(sc[t]) - sm) / ss
                for m in MONITORS:
                    al = mons[m].alarms(zg if m in ("M1", "M3") else zs); ma = mon_acc[m]
                    if cond == "S0":
                        ma["pre_fa"] += bool(al)
                    else:
                        if al and al[0] < onset: ma["pre_fa"] += 1
                        post = [a for a in al if a >= onset]
                        if post: ma["det"] += 1; ma["delays"].append(post[0] - onset)
                for scen in ("fixed", "retune"):
                    thr = np.full(L, t_rej)
                    if scen == "retune" and cond != "S0":
                        thr[onset + RETUNE_DELAY:] = t_new
                    contested = np.where(thr > t_rej, (sc > t_rej) & (sc <= thr), sc > thr)
                    for mname_ in ("M3", "M1"):
                        warn = mons[mname_].warning_mask(zg, L)
                        for rvn, rv in REVIEWERS.items():
                            o = simulate(sc, lab, thr, band_p1, band_narrow, unc_delta, warn, contested, rv,
                                         np.random.default_rng([SEED, rep, 11]))
                            for pol, d in o.items():
                                if pol != "P3" and mname_ == "M1": continue
                                key = (scen, rvn, pol if pol != "P3" else f"P3_{mname_}")
                                a = acc.setdefault(key, {k: 0.0 for k in d})
                                for k, v in d.items(): a[k] += v
            cr["monitors"] = {m: {("false_alarm_prob_full_stream" if cond == "S0" else "false_alarm_before_onset"): r4(v["pre_fa"] / REPS),
                                  "detected_after_onset": None if cond == "S0" else r4(v["det"] / REPS),
                                  "median_delay_parts": r4(np.median(v["delays"])) if v["delays"] else None}
                              for m, v in mon_acc.items()}
            pol_out = {}
            for (scen, rvn, pol), a in acc.items():
                tot = {k: r4(v / REPS) for k, v in a.items()}
                tot["escape_rate"] = r4(a["N_E"] / max(1, a["N_def"])); tot["false_reject_rate"] = r4(a["N_R"] / max(1, a["N_good"]))
                tot["hold_rate"] = r4(a["N_H"] / max(1, a["L"])); tot["inspection_rate"] = r4(a["N_I"] / max(1, a["L"]))
                tot["mean_delay_per_held"] = r4(a["T_D"] / a["N_H"]) if a["N_H"] else None
                pol_out.setdefault(scen, {}).setdefault(rvn, {})[pol] = tot
            cr["policies"] = pol_out
            R["conditions"][cond] = cr
        R["seconds_total"] = r4(time.time() - t_start); R["peak_rss_mb_end"] = r4(rss_mb())
        cres["resolution"][str(side)] = R
        log(f"  {side}px: AUROC={R['dev_auroc_clean']} recall@t={R['dev_recall_at_t']} small={R['small_defect_recall_at_t']} "
            f"ms/img={R['ms_per_image_clean']} bankMB={R['memory_bank_mb_before_subsample']} rssMB={R['peak_rss_mb_end']} h={R['monitor_h']}")
        for k, v in rob.items():
            log(f"    robustness {k:13s} " + " ".join(f"{m}: p={v[m]['stream_false_alarm_prob']} /1000={v[m]['false_alarms_per_1000_parts']} win={v[m]['share_of_windows_with_alarm']}" for m in MONITORS))
        for cond in CONDS + ["S5"]:
            cr = R["conditions"][cond]; pf = cr["policies"]["fixed"]["r90_95"]; prt = cr["policies"]["retune"]["r90_95"]
            fa_k = "false_alarm_prob_full_stream" if cond == "S0" else "false_alarm_before_onset"
            log(f"  {cond:4s} FR={cr.get('false_reject_at_t')} rec={cr.get('recall_at_t')} recRT={cr.get('recall_at_retuned')} "
                f"cls={str(cr.get('effect_class_fixed', '-'))[:7]}/{str(cr.get('effect_class_retuned', '-'))[:7]} "
                f"ctr={cr.get('contrast_ratio_median')}/{cr.get('contrast_ratio_median_small')} | "
                + " ".join(f"{m} fa={cr['monitors'][m][fa_k]} det={cr['monitors'][m]['detected_after_onset']} d={cr['monitors'][m]['median_delay_parts']}" for m in ("M1", "M3"))
                + f" | FIX esc P1={pf['P1']['escape_rate']} P3={pf['P3_M3']['escape_rate']} FR P1={pf['P1']['false_reject_rate']} P3={pf['P3_M3']['false_reject_rate']} hold={pf['P3_M3']['hold_rate']} dly={pf['P3_M3']['mean_delay_per_held']}"
                + f" | RT esc P1={prt['P1']['escape_rate']} P3={prt['P3_M3']['escape_rate']} FR P1={prt['P1']['false_reject_rate']} P3={prt['P3_M3']['false_reject_rate']} hold={prt['P3_M3']['hold_rate']}")
    result["categories"][c] = cres

result["environment"] = {"python": sys.version.split()[0], "machine": platform.platform(), "cpu_count": os.cpu_count(),
                         "note": "GitHub-hosted runner CPU; not an edge device"}
tag = f"_{ONLY}" if ONLY else ""
json.dump(result, open(OUT / f"feasibility{tag}.json", "w"), indent=1)
open(OUT / f"feasibility_log{tag}.txt", "w").write("\n".join(log_lines) + "\n")
blob = json.dumps(result, separators=(",", ":"))
print("===FEASIBILITY_JSON_BEGIN===")
for i in range(0, len(blob), 4000):
    print("JSON|" + blob[i:i + 4000])
print("===FEASIBILITY_JSON_END===")
