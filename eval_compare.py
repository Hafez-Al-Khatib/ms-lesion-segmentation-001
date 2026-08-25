"""Honest side-by-side evaluation of two checkpoints on the held-out cases.

Usage:
    python eval_compare.py runs/baseline_epoch314_dice0.527.pt runs/best.pt

Reports per-case dice/recall/precision plus the aggregate, so an improvement
claim can be checked rather than taken on faith. Note the caveat printed at
the end: these 8 cases were also used for checkpoint selection during
training, so the aggregate is optimistic for BOTH models - it is a fair
relative comparison, not an unbiased absolute estimate.
"""
import sys
sys.path.insert(0, ".")
import numpy as np
import torch
from scipy import ndimage
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    AsDiscreted, EnsureTyped,
)
from src.config import load_config
from src.model import build_model
from src.infer import preprocess, predict_volume

VAL_CASES = ["013", "015", "016", "018", "019", "020", "021", "024"]

cfg = load_config("configs/config.yaml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

label_tf = Compose([
    LoadImaged(keys=["label"]),
    EnsureChannelFirstd(keys=["label"]),
    AsDiscreted(keys=["label"], threshold=0.5),
    Orientationd(keys=["label"], axcodes="RAS"),
    Spacingd(keys=["label"], pixdim=(1.0, 1.0, 1.0), mode="nearest"),
    EnsureTyped(keys=["label"]),
])

# preprocess once per case (identical for both models), then reuse
print("preprocessing cases...", flush=True)
prepped = {}
for cid in VAL_CASES:
    root = cfg["data"]["data_root"]
    img = preprocess([f"{root}/images/{cid}_tp1.nii.gz",
                      f"{root}/images/{cid}_tp2.nii.gz"], cfg)
    gt = label_tf({"label": f"{root}/labels/{cid}.nii.gz"})["label"].numpy()[0].astype(bool)
    prepped[cid] = (img, gt)
print("done\n", flush=True)


def lesion_detection_counts(pred, gt, min_overlap=0.1):
    """Lesion-WISE detection counts, the metric family the MSSEG-2 challenge
    actually ranked on (reported there as F1), rather than voxel-wise dice.

    Voxel dice is a poor primary metric for this task: lesions here can be
    ~20 voxels, so a one-voxel boundary disagreement moves dice enormously,
    and clinicians care first about "did it find the lesion", not about exact
    boundary agreement. A ground-truth lesion counts as detected when at
    least `min_overlap` of its voxels are covered by the prediction; a
    predicted component overlapping no ground-truth lesion is a false
    positive. Definitions of the overlap rule vary between papers, so this
    number is comparable in spirit - not exactly - to published values.
    """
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
    return tp, fp, fn, n_gt, n_pr


def evaluate(ckpt_path):
    model = build_model(cfg).to(device)
    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck["model"])
    model.eval()
    rows, dices = {}, []
    for cid in VAL_CASES:
        img, gt = prepped[cid]
        prob, _ = predict_volume(model, img, cfg, device, mc_dropout=False)
        pred = (prob > cfg["inference"]["threshold"]).numpy()[0].astype(bool)
        if gt.shape != pred.shape:
            s = tuple(min(a, b) for a, b in zip(gt.shape, pred.shape))
            gt2, pred = gt[:s[0], :s[1], :s[2]], pred[:s[0], :s[1], :s[2]]
        else:
            gt2 = gt
        tp = int((pred & gt2).sum()); fp = int((pred & ~gt2).sum()); fn = int((~pred & gt2).sum())
        den = 2 * tp + fp + fn
        d = (2 * tp / den) if den > 0 else float("nan")
        ltp, lfp, lfn, n_gt, n_pr = lesion_detection_counts(pred, gt2)
        rows[cid] = dict(gt=int(gt2.sum()), pred=int(pred.sum()), tp=tp, fp=fp, fn=fn, dice=d,
                          ltp=ltp, lfp=lfp, lfn=lfn, n_gt=n_gt, n_pr=n_pr)
        dices.append(d)
    del model
    torch.cuda.empty_cache()
    # Pool lesion counts across all cases before computing F1 (a per-case F1
    # average would be dominated by cases holding one or two lesions).
    LTP = sum(r["ltp"] for r in rows.values())
    LFP = sum(r["lfp"] for r in rows.values())
    LFN = sum(r["lfn"] for r in rows.values())
    prec = LTP / (LTP + LFP) if (LTP + LFP) else float("nan")
    rec = LTP / (LTP + LFN) if (LTP + LFN) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else float("nan")
    return rows, float(np.nanmean(dices)), ck.get("epoch"), dict(
        ltp=LTP, lfp=LFP, lfn=LFN, precision=prec, recall=rec, f1=f1)


a_path, b_path = sys.argv[1], sys.argv[2]
print(f"A = {a_path}"); rows_a, mean_a, ep_a, les_a = evaluate(a_path)
print(f"B = {b_path}"); rows_b, mean_b, ep_b, les_b = evaluate(b_path)

print(f"\nA: epoch {ep_a}    B: epoch {ep_b}\n")
print(f"{'case':>5} {'GT':>6} | {'A pred':>7} {'A fp':>6} {'A dice':>7} | "
      f"{'B pred':>7} {'B fp':>6} {'B dice':>7} | {'delta':>7}")
print("-" * 78)
for cid in VAL_CASES:
    a, b = rows_a[cid], rows_b[cid]
    dl = b["dice"] - a["dice"]
    ds = "   n/a " if np.isnan(dl) else f"{dl:+7.4f}"
    ad = "   n/a " if np.isnan(a["dice"]) else f"{a['dice']:7.4f}"
    bd = "   n/a " if np.isnan(b["dice"]) else f"{b['dice']:7.4f}"
    print(f"{cid:>5} {a['gt']:>6} | {a['pred']:>7} {a['fp']:>6} {ad} | "
          f"{b['pred']:>7} {b['fp']:>6} {bd} | {ds}")
print("-" * 78)
print(f"{'MEAN':>5} {'':>6} | {'':>7} {'':>6} {mean_a:7.4f} | {'':>7} {'':>6} {mean_b:7.4f} | "
      f"{mean_b-mean_a:+7.4f}")

tot_fp_a = sum(r["fp"] for r in rows_a.values())
tot_fp_b = sum(r["fp"] for r in rows_b.values())
print(f"\ntotal false-positive voxels:  A={tot_fp_a}   B={tot_fp_b}   ({tot_fp_b-tot_fp_a:+d})")

print("\n=== lesion-wise detection (the metric MSSEG-2 actually ranked on) ===")
print(f"{'':<12}{'TP':>5}{'FP':>5}{'FN':>5}{'precision':>11}{'recall':>9}{'F1':>9}")
for nm, L in (("A baseline", les_a), ("B new", les_b)):
    print(f"{nm:<12}{L['ltp']:>5}{L['lfp']:>5}{L['lfn']:>5}"
          f"{L['precision']:>11.4f}{L['recall']:>9.4f}{L['f1']:>9.4f}")
print(f"{'delta F1':<12}{'':>15}{'':>11}{'':>9}{les_b['f1']-les_a['f1']:>+9.4f}")

print("""
CAVEATS - read before quoting any of these numbers:
 * n=8 validation cases, 2 of which contain no lesions at all. Confidence
   intervals on every number here are wide; single cases move the mean a lot.
 * These same 8 cases were used for checkpoint selection during training, so
   both models' scores are optimistically biased. There is no held-out test
   set: the official MSSEG-2 test set (60 cases) is not public.
 * Published challenge results (e.g. F1 ~0.54 for the top methods) were
   computed on that official 60-case test set under the organisers' exact
   protocol. These numbers are NOT directly comparable to them - treat them
   as an internal A/B comparison only.""")
