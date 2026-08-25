"""One-time cache of the dataset already reoriented to RAS and resampled to
1mm isotropic, written to a parallel data root.

Why: the training pipeline was re-doing LoadImaged -> Orientationd ->
Spacingd on every case every epoch. That is both the dominant per-epoch cost
and the peak-memory event - one case here loads as 2x256x448x512 float32
(448MB raw, several multiples of that during resampling), which repeatedly
exhausted RAM on this machine and killed training. Doing it once up front
means each epoch afterwards loads a volume that is already at the target
geometry, so the in-pipeline Orientationd/Spacingd become near no-ops.

Processes strictly one case at a time and frees aggressively, so peak memory
stays near a single volume.

    python scripts/cache_resampled.py --src ./data --out ./data_1mm
"""
import argparse
import gc
import os

import numpy as np
import nibabel as nib
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
)


def build_tf(keys, mode):
    return Compose([
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=keys, pixdim=(1.0, 1.0, 1.0), mode=mode),
    ])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="./data")
    p.add_argument("--out", default="./data_1mm")
    args = p.parse_args()

    src_img = os.path.join(args.src, "images")
    src_lbl = os.path.join(args.src, "labels")
    out_img = os.path.join(args.out, "images")
    out_lbl = os.path.join(args.out, "labels")
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lbl, exist_ok=True)

    case_ids = sorted({f.split("_tp1")[0] for f in os.listdir(src_img) if "_tp1" in f})
    print(f"[cache] {len(case_ids)} cases -> {args.out}", flush=True)

    img_tf = build_tf(["image"], "bilinear")
    lbl_tf = build_tf(["label"], "nearest")

    for n, cid in enumerate(case_ids, 1):
        done = all(os.path.exists(os.path.join(d, f)) for d, f in (
            (out_img, f"{cid}_tp1.nii.gz"), (out_img, f"{cid}_tp2.nii.gz"),
            (out_lbl, f"{cid}.nii.gz")))
        if done:
            print(f"  [{n}/{len(case_ids)}] {cid} already cached", flush=True)
            continue

        # timepoints one at a time (not stacked) to halve peak memory
        for tp in ("tp1", "tp2"):
            d = img_tf({"image": os.path.join(src_img, f"{cid}_{tp}.nii.gz")})
            arr = np.asarray(d["image"][0], dtype=np.float32)
            aff = np.asarray(d["image"].affine)
            nib.save(nib.Nifti1Image(arr, aff), os.path.join(out_img, f"{cid}_{tp}.nii.gz"))
            shape = arr.shape
            del d, arr
            gc.collect()

        d = lbl_tf({"label": os.path.join(src_lbl, f"{cid}.nii.gz")})
        arr = np.asarray(d["label"][0]).astype(np.uint8)
        aff = np.asarray(d["label"].affine)
        nib.save(nib.Nifti1Image(arr, aff), os.path.join(out_lbl, f"{cid}.nii.gz"))
        pos = int(arr.sum())
        del d, arr
        gc.collect()

        print(f"  [{n}/{len(case_ids)}] {cid} -> {shape}  label_vox={pos}", flush=True)

    print("[cache] done", flush=True)


if __name__ == "__main__":
    main()
