"""Measure REAL spatial agreement between predictions and ground truth.

Voxel counts matching (38 predicted vs 40 true) proves nothing about
location. This computes actual overlap per case.
"""
import sys, os
sys.path.insert(0, ".")
import numpy as np
import torch
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    AsDiscreted, EnsureTyped,
)
from src.config import load_config
from src.model import build_model
from src.infer import preprocess, predict_volume

cfg = load_config("configs/config.yaml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VAL_CASES = ["013", "015", "016", "018", "019", "020", "021", "024"]

# Same label pipeline the training-time validation used, so numbers are comparable
label_tf = Compose([
    LoadImaged(keys=["label"]),
    EnsureChannelFirstd(keys=["label"]),
    AsDiscreted(keys=["label"], threshold=0.5),
    Orientationd(keys=["label"], axcodes="RAS"),
    Spacingd(keys=["label"], pixdim=(1.0, 1.0, 1.0), mode="nearest"),
    EnsureTyped(keys=["label"]),
])

model = build_model(cfg).to(device)
ckpt = torch.load("runs/best.pt", map_location=device)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"checkpoint epoch {ckpt.get('epoch')} reported best_dice {ckpt.get('best_dice'):.4f}\n", flush=True)

print(f"{'case':>5} {'gt_vox':>8} {'pred_vox':>9} {'TP':>6} {'FP':>7} {'FN':>6} {'dice':>7} {'recall':>7} {'prec':>7}")
print("-" * 72)

dices = []
for cid in VAL_CASES:
    img_paths = [f"data/images/{cid}_tp1.nii.gz", f"data/images/{cid}_tp2.nii.gz"]
    image = preprocess(img_paths, cfg)
    prob, _ = predict_volume(model, image, cfg, device, mc_dropout=False)
    pred = (prob > cfg["inference"]["threshold"]).numpy()[0].astype(np.uint8)

    gt = label_tf({"label": f"data/labels/{cid}.nii.gz"})["label"].numpy()[0].astype(np.uint8)

    # shapes should match (same transforms); crop to the common region if off by a voxel
    if gt.shape != pred.shape:
        s = tuple(min(a, b) for a, b in zip(gt.shape, pred.shape))
        print(f"  [!] shape mismatch {cid}: gt {gt.shape} vs pred {pred.shape} -> cropping to {s}")
        gt = gt[:s[0], :s[1], :s[2]]
        pred = pred[:s[0], :s[1], :s[2]]

    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    denom = 2 * tp + fp + fn
    dice = (2 * tp / denom) if denom > 0 else float("nan")
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    dices.append(dice)

    print(f"{cid:>5} {int(gt.sum()):>8} {int(pred.sum()):>9} {tp:>6} {fp:>7} {fn:>6} "
          f"{dice:>7.4f} {recall:>7.4f} {prec:>7.4f}", flush=True)

valid = [d for d in dices if not np.isnan(d)]
print("-" * 72)
print(f"mean dice over {len(valid)} cases with defined dice: {np.mean(valid):.4f}")
print(f"cases with dice == 0 (zero overlap): {sum(1 for d in valid if d == 0)}/{len(valid)}")
