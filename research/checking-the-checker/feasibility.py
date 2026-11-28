"""Feasibility study for 'Checking the Checker' (paper 2).

Development data only. Held-out evaluation images are listed and hashed in the
split manifest but are never loaded, scored or looked at here.

Outputs (in OUT_DIR):
  manifest.csv          image-level split (category, relpath, label, partition, sha256)
  feasibility.json      counts, clean dev AUROC, per-condition effects, monitor delays, timing
  feasibility_log.txt   human-readable summary
  environment.txt       python and package versions
"""
import csv, hashlib, json, os, sys, time, platform, random
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

DATA = Path(os.environ.get("VISA_DIR", "data/VisA"))
OUT = Path(os.environ.get("OUT_DIR", "out"))
FAKE = os.environ.get("FAKE", "0") == "1"          # local smoke test without weights
SEED = 20261128
RES = 224
CORESET = 0.10            # random patch subsample of the memory bank (feasibility simplification)
PROJ_DIM = 384
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)
random.seed(SEED)

import torch, torchvision, faiss
from sklearn.metrics import roc_auc_score
torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))

log_lines = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)

# ---------------------------------------------------------------- split manifest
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
    nperm = crng.permutation(len(normals)); aperm = crng.permutation(len(anoms))
    n = len(normals); a = len(anoms)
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

counts = {}
for c in cats:
    cc = {}
    for part in ("memory", "calib", "dev", "eval"):
        for lab in (0, 1):
            k = f"{part}_{'anom' if lab else 'norm'}"
            cc[k] = sum(1 for r in rows if r[0] == c and r[3] == part and r[2] == lab)
    counts[c] = {k: v for k, v in cc.items() if v}
log(f"categories: {len(cats)}  images: {len(rows)}  manifest sha256: {manifest_sha}")

# ---------------------------------------------------------------- model
if FAKE:
    net = torchvision.models.wide_resnet50_2(weights=None)
else:
    net = torchvision.models.wide_resnet50_2(weights=torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
net.eval()
feats = {}
net.layer2.register_forward_hook(lambda m, i, o: feats.__setitem__("l2", o))
net.layer3.register_forward_hook(lambda m, i, o: feats.__setitem__("l3", o))
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
g = torch.Generator().manual_seed(SEED)
PROJ = torch.randn(1536, PROJ_DIM, generator=g) / PROJ_DIM ** 0.5

def load224(p):
    im = Image.open(p).convert("RGB")
    w, h = im.size; s = 256 / min(w, h)
    im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BILINEAR)
    w, h = im.size; l, t = (w - RES) // 2, (h - RES) // 2
    return im.crop((l, t, l + RES, t + RES))

# distribution-shift conditions (applied after resize/crop, before the network)
def shift(im, cond):
    if cond == "S0": return im
    if cond == "S1": return ImageEnhance.Brightness(im).enhance(1.10)
    if cond == "S2": return ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(0.65)).enhance(0.70)
    if cond == "S3": return im.filter(ImageFilter.GaussianBlur(2.0))
    if cond == "S4":
        return im.transform(im.size, Image.AFFINE, (1, 0, 12, 0, 1, 8), resample=Image.BILINEAR,
                            fillcolor=(124, 116, 104)).rotate(3, resample=Image.BILINEAR, fillcolor=(124, 116, 104))
    if cond.startswith("B"):  # gradual blur ramp levels for S5
        return im.filter(ImageFilter.GaussianBlur(float(cond[1:]) * 0.75))
    raise ValueError(cond)

CONDS = ["S0", "S1", "S2", "S3", "S4"]
RAMP = ["B1", "B2", "B3", "B4"]

@torch.no_grad()
def embed(ims):
    x = torch.stack([torch.from_numpy(np.asarray(i, dtype=np.float32) / 255.).permute(2, 0, 1) for i in ims])
    x = (x - MEAN) / STD
    net(x)
    l2 = torch.nn.functional.avg_pool2d(feats["l2"], 3, 1, 1)
    l3 = torch.nn.functional.avg_pool2d(feats["l3"], 3, 1, 1)
    l3 = torch.nn.functional.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
    f = torch.cat([l2, l3], 1)                       # B x 1536 x 28 x 28
    glob = feats["l3"].mean(dim=(2, 3))              # B x 1024 global descriptor for the drift monitor
    patches = f.permute(0, 2, 3, 1).reshape(f.shape[0], -1, 1536) @ PROJ
    return patches.numpy().astype(np.float32), glob.numpy().astype(np.float32)

def run(paths, cond, bs=16):
    P, G = [], []
    for i in range(0, len(paths), bs):
        p, gl = embed([shift(load224(q), cond) for q in paths[i:i + bs]])
        P.append(p); G.append(gl)
    return np.concatenate(P), np.concatenate(G)

# ---------------------------------------------------------------- per category
result = {"seed": SEED, "res": RES, "coreset": CORESET, "proj_dim": PROJ_DIM, "fake": FAKE,
          "manifest_sha256": manifest_sha, "counts": counts, "categories": {}}
t_feat, n_feat = 0.0, 0

for c in cats:
    sel = lambda part, lab: [p for cc, p, l, pt in rows if cc == c and pt == part and l == lab]
    mem, cal, devn, deva = sel("memory", 0), sel("calib", 0), sel("dev", 0), sel("dev", 1)
    log(f"\n[{c}] memory={len(mem)} calib={len(cal)} dev_norm={len(devn)} dev_anom={len(deva)}")

    t0 = time.time()
    mp, mem_glob = run(mem, "S0")
    t_feat += time.time() - t0; n_feat += len(mem)
    bank = mp.reshape(-1, PROJ_DIM)
    keep = rng.choice(len(bank), size=max(1000, int(len(bank) * CORESET)), replace=False)
    index = faiss.IndexFlatL2(PROJ_DIM); index.add(np.ascontiguousarray(bank[keep]))
    del mp, bank

    def score(P):
        d, _ = index.search(np.ascontiguousarray(P.reshape(-1, PROJ_DIM)), 1)
        return np.sqrt(d[:, 0]).reshape(P.shape[0], -1).max(1)

    S, Gd = {}, {}
    for cond in CONDS + RAMP:
        if cond in RAMP:
            parts = [("devn", devn), ("deva", deva)]
        else:
            parts = [("cal", cal), ("devn", devn), ("deva", deva)]
        for name, paths in parts:
            t0 = time.time()
            P, G = run(paths, cond)
            t_feat += time.time() - t0; n_feat += len(paths)
            S[(cond, name)] = score(P); Gd[(cond, name)] = G

    # calibration on clean calib normals: auto-reject threshold at 1% false rejection
    cal0 = S[("S0", "cal")]
    t_rej = float(np.quantile(cal0, 0.99))
    # label-free monitor statistic: standardised squared distance of global descriptor to calib reference
    # reference fitted on the clean memory normals; standardised on the (unseen) clean calib normals
    mu = mem_glob.mean(0); sd = mem_glob.std(0) + 1e-6
    def gdist(G): return np.log(((G - mu) / sd) ** 2 @ np.ones(G.shape[1]) / G.shape[1] + 1e-9)
    ref_g = gdist(Gd[("S0", "cal")]); gm, gs = ref_g.mean(), ref_g.std() + 1e-9
    ref_s = cal0; sm, ss = ref_s.mean(), ref_s.std() + 1e-9

    cres = {"n": {"memory": len(mem), "calib": len(cal), "dev_norm": len(devn), "dev_anom": len(deva)},
            "t_reject_calib_q99": t_rej, "conditions": {}}
    if len(deva) and len(devn):
        y = np.r_[np.zeros(len(devn)), np.ones(len(deva))]
        cres["dev_auroc_clean"] = float(roc_auc_score(y, np.r_[S[("S0", "devn")], S[("S0", "deva")]]))
    for cond in CONDS + RAMP:
        sn, sa = S[(cond, "devn")], S[(cond, "deva")]
        cres["conditions"][cond] = {
            "dev_normal_flag_rate_at_clean_threshold": float((sn > t_rej).mean()),
            "dev_anomaly_recall_at_clean_threshold": float((sa > t_rej).mean()) if len(sa) else None,
            "dev_auroc": float(roc_auc_score(np.r_[np.zeros(len(sn)), np.ones(len(sa))], np.r_[sn, sa])) if len(sa) else None,
            "median_score_shift_normals": float(np.median(sn) - np.median(S[("S0", "devn")])),
            "monitor_z_global_median": float(np.median((gdist(Gd[(cond, "devn")]) - gm) / gs)),
            "monitor_z_score_median": float(np.median((sn - sm) / ss)),
        }

    # ---------------- CUSUM feasibility on dev streams (no image reuse inside a stream)
    def cusum_alarm(z, k=0.5, h=8.0):
        s = 0.0
        for t, v in enumerate(z):
            s = max(0.0, s + v - k)
            if s > h: return t
        return None
    # choose h on clean calib permutations so that false warnings within 100 images are rare
    calz = (ref_g - gm) / gs
    hs = [4.0, 6.0, 8.0, 10.0, 14.0, 20.0]
    h_sel = hs[-1]
    stream_len_ref = max(len(devn), 60)
    for h in hs:
        # bootstrap clean streams of realistic length from the held-apart calib half
        fa = np.mean([cusum_alarm(rng.choice(calz, size=stream_len_ref, replace=True), h=h) is not None
                      for _ in range(400)])
        if fa <= 0.05: h_sel = h; break
    cres["cusum"] = {"k": 0.5, "h_selected_on_calib": h_sel}
    onset = 30
    for cond in CONDS + ["S5"]:
        delays, pre_fa, miss, done = [], 0, 0, 0
        reps = 200
        for _ in range(reps):
            order_n = rng.permutation(len(devn)); order_a = rng.permutation(len(deva))
            # stream: prevalence ~5% defects, built without reuse from dev pool
            n_pre = min(onset, len(devn))
            post_len = len(devn) - n_pre
            if post_len <= 5: break
            done += 1
            if cond == "S5":
                lv = np.minimum(4, 1 + np.arange(post_len) // max(1, post_len // 4))
                zpost = np.array([(gdist(Gd[(f"B{l}", "devn")][[order_n[n_pre + j]]])[0] - gm) / gs for j, l in enumerate(lv)])
            else:
                zpost = (gdist(Gd[(cond, "devn")][order_n[n_pre:]]) - gm) / gs
            zpre = (gdist(Gd[("S0", "devn")][order_n[:n_pre]]) - gm) / gs
            al = cusum_alarm(np.r_[zpre, zpost], h=h_sel)
            if al is not None and al < n_pre: pre_fa += 1
            elif al is None: miss += 1
            else: delays.append(al - n_pre)
        cres["conditions"].setdefault(cond, {})["stream"] = {
            "reps": done, "stream_len": len(devn), "onset": onset,
            "pre_onset_false_warning_rate": pre_fa / max(1, done),
            "missed_within_stream_rate": miss / max(1, done),
            "note": "monitor streams use dev normals only; defects are not part of the monitor stream",
            "median_delay_images": float(np.median(delays)) if delays else None,
        }
    result["categories"][c] = cres
    cs = cres["conditions"]
    log(f"  clean dev AUROC={cres.get('dev_auroc_clean', float('nan')):.3f}  t_rej={t_rej:.3f}  CUSUM h={h_sel}")
    for cond in CONDS + ["S5"]:
        r = cs[cond]; st = r.get("stream", {})
        log(f"  {cond}: normFlag={r.get('dev_normal_flag_rate_at_clean_threshold', float('nan')):.3f} "
            f"anomRecall={(r.get('dev_anomaly_recall_at_clean_threshold') or float('nan')):.3f} "
            f"zG={r.get('monitor_z_global_median', float('nan')):+.2f} "
            f"preFA={st.get('pre_onset_false_warning_rate', float('nan')):.2f} "
            f"miss={st.get('missed_within_stream_rate', float('nan')):.2f} "
            f"delay={st.get('median_delay_images')}")

result["timing"] = {"images_embedded": n_feat, "seconds": t_feat,
                    "ms_per_image_embed_and_preprocess": 1000 * t_feat / max(1, n_feat),
                    "machine": platform.platform(), "cpu_count": os.cpu_count(),
                    "note": "GitHub-hosted runner CPU; not an edge device"}
log(f"\nembedding time: {result['timing']['ms_per_image_embed_and_preprocess']:.1f} ms/image on {os.cpu_count()} CPUs")
json.dump(result, open(OUT / "feasibility.json", "w"), indent=1)
open(OUT / "feasibility_log.txt", "w").write("\n".join(log_lines) + "\n")
import importlib.metadata as md
env = [f"python {sys.version.split()[0]}"] + [f"{p} {md.version(p)}" for p in
       ("torch", "torchvision", "faiss-cpu", "numpy", "scikit-learn", "pillow")]
open(OUT / "environment.txt", "w").write("\n".join(env) + "\n")
