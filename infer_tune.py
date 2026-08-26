"""Inference-time tuning: threshold search + checkpoint ensemble.

No retraining. Scans every threshold on the validation cases for each
available checkpoint and for an ensemble of checkpoints, then reports the
best single threshold per metric.

Usage:
    python infer_tune.py
"""
import sys
sys.path.insert(0, ".")
import os
import numpy as np
import torch
from scipy import ndimage

from src.config import load_config
from src.model import build_model
from src.infer import preprocess, predict_volume

VAL_CASES = ["013", "015", "016", "018", "019", "020", "021", "024"]
CHECKPOINTS = [
    ("best", "runs/best.pt"),
    ("baseline", "runs/baseline_epoch314_dice0.527.pt"),
    ("v2", "runs/v2_best_epoch379_dice0.4917.pt"),
]

THRESHOLDS = np.round(np.arange(0.05, 0.95, 0.05), 2)

cfg = load_config("configs/config.yaml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_label(cid):
    from monai.transforms import (
        Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
        Spacingd, AsDiscreted, EnsureTyped,
    )
    tf = Compose([
        LoadImaged(keys=["label"]),
        EnsureChannelFirstd(keys=["label"]),
        AsDiscreted(keys=["label"], threshold=0.5),
        Orientationd(keys=["label"], axcodes="RAS"),
        Spacingd(keys=["label"], pixdim=(1.0, 1.0, 1.0), mode="nearest"),
        EnsureTyped(keys=["label"]),
    ])
    root = cfg["data"]["data_root"]
    return tf({"label": f"{root}/labels/{cid}.nii.gz"})["label"].numpy()[0].astype(bool)


def dice(pred, gt):
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    den = 2 * tp + fp + fn
    return (2 * tp / den, tp, fp, fn) if den > 0 else (float("nan"), tp, fp, fn)


def lesion_f1(pred, gt, min_overlap=0.1):
    gt_lab, n_gt = ndimage.label(gt)
    pr_lab, n_pr = ndimage.label(pred)
    tp = 0
    for i in range(1, n_gt + 1):
        comp = gt_lab == i
        if (pred & comp).sum() >= max(1, min_overlap * comp.sum()):
            tp += 1
    fp = 0
    for j in range(1, n_pr + 1):
        comp = pr_lab == j
        if not (gt & comp).any():
            fp += 1
    fn = n_gt - tp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return f1, tp, fp, fn, n_gt, n_pr


# Pre-load images + labels
print("preprocessing cases...", flush=True)
prepped = {}
for cid in VAL_CASES:
    root = cfg["data"]["data_root"]
    img = preprocess([f"{root}/images/{cid}_tp1.nii.gz",
                      f"{root}/images/{cid}_tp2.nii.gz"], cfg)
    gt = load_label(cid)
    prepped[cid] = (img, gt)
print("done\n", flush=True)


# Load each model and cache probability maps
probs = {}
epochs = {}
for name, path in CHECKPOINTS:
    if not os.path.exists(path):
        print(f"[skip] {path} not found")
        continue
    model = build_model(cfg).to(device)
    ck = torch.load(path, map_location=device)
    model.load_state_dict(ck["model"])
    model.eval()
    epochs[name] = ck.get("epoch", -1)
    case_probs = {}
    for cid in VAL_CASES:
        img, _ = prepped[cid]
        prob, _ = predict_volume(model, img, cfg, device, mc_dropout=False)
        case_probs[cid] = prob.numpy()[0]
        print(f"[probs] {name} ep{epochs[name]} {cid} shape={case_probs[cid].shape}")
    probs[name] = case_probs
    del model
    torch.cuda.empty_cache()

# Build ensemble average of all loaded checkpoints
if len(probs) > 1:
    ens_probs = {}
    for cid in VAL_CASES:
        stack = np.stack([probs[n][cid] for n in probs], axis=0)
        ens_probs[cid] = stack.mean(axis=0)
    probs["ensemble"] = ens_probs


def evaluate(name, threshold):
    dices, f1s = [], []
    totals = {"tp": 0, "fp": 0, "fn": 0, "ltp": 0, "lfp": 0, "lfn": 0}
    for cid in VAL_CASES:
        gt = prepped[cid][1]
        pred_arr = (probs[name][cid] > threshold)
        if gt.shape != pred_arr.shape:
            s = tuple(min(a, b) for a, b in zip(gt.shape, pred_arr.shape))
            gt2 = gt[:s[0], :s[1], :s[2]]
            pred_arr = pred_arr[:s[0], :s[1], :s[2]]
        else:
            gt2 = gt
        pred = pred_arr.astype(bool)
        d, tp, fp, fn = dice(pred, gt2)
        f1, ltp, lfp, lfn, n_gt, n_pr = lesion_f1(pred, gt2)
        dices.append(d)
        f1s.append(f1)
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        totals["ltp"] += ltp
        totals["lfp"] += lfp
        totals["lfn"] += lfn
    mean_dice = float(np.nanmean(dices))
    mean_f1 = float(np.nanmean(f1s))
    # pooled lesion F1
    p_prec = totals["ltp"] / (totals["ltp"] + totals["lfp"]) if (totals["ltp"] + totals["lfp"]) else 0.0
    p_rec = totals["ltp"] / (totals["ltp"] + totals["lfn"]) if (totals["ltp"] + totals["lfn"]) else 0.0
    pooled_f1 = 2 * p_prec * p_rec / (p_prec + p_rec) if (p_prec + p_rec) else 0.0
    return mean_dice, pooled_f1, totals


print("\n=== threshold scan ===\n")
for name in probs:
    print(f"\n{name.upper()} (epoch {epochs.get(name, 'ensemble')})\n")
    best = {"dice": (-1, 0), "f1": (-1, 0)}
    rows = []
    for thr in THRESHOLDS:
        md, pf1, _ = evaluate(name, thr)
        rows.append((thr, md, pf1))
        if md > best["dice"][0]:
            best["dice"] = (md, thr)
        if pf1 > best["f1"][0]:
            best["f1"] = (pf1, thr)
    print(f"{'thr':>5} {'mean_dice':>10} {'pooled_f1':>10}")
    for thr, md, pf1 in rows:
        print(f"{thr:5.2f} {md:10.4f} {pf1:10.4f}")
    print(f"BEST mean_dice = {best['dice'][0]:.4f} @ thr={best['dice'][1]:.2f}")
    print(f"BEST pooled_f1 = {best['f1'][0]:.4f} @ thr={best['f1'][1]:.2f}")
