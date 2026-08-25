"""Generate tiny synthetic 'brain-like' NIfTI volumes so the whole pipeline
(train -> infer -> interpret) can be smoke-tested without the MSSEG dataset.

    python scripts/make_synthetic_data.py --out ./data --n 6
"""
import os
import argparse

import numpy as np
import nibabel as nib


def make_case(shape=(96, 96, 96), n_lesions=8, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.normal(500, 80, shape).astype(np.float32)          # background
    yy, xx, zz = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    brain = ((yy - 48) ** 2 / 40**2 + (xx - 48) ** 2 / 38**2 +
             (zz - 48) ** 2 / 42**2) < 1                          # ellipsoid
    img[brain] += 600
    seg = np.zeros(shape, np.uint8)
    for _ in range(n_lesions):
        c = [rng.integers(20, s - 20) for s in shape]
        r = rng.integers(2, 5)
        blob = ((yy - c[0]) ** 2 + (xx - c[1]) ** 2 + (zz - c[2]) ** 2) < r**2
        blob &= brain
        seg[blob] = 1
        img[blob] += 900                                          # bright lesions
    return img, seg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="./data")
    p.add_argument("--n", type=int, default=6)
    args = p.parse_args()
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "labels"), exist_ok=True)
    for i in range(args.n):
        img, seg = make_case(seed=i)
        nib.save(nib.Nifti1Image(img, np.eye(4)),
                 os.path.join(args.out, "images", f"case_{i:02d}.nii.gz"))
        nib.save(nib.Nifti1Image(seg, np.eye(4)),
                 os.path.join(args.out, "labels", f"case_{i:02d}.nii.gz"))
    print(f"wrote {args.n} synthetic cases to {args.out}/")


if __name__ == "__main__":
    main()
