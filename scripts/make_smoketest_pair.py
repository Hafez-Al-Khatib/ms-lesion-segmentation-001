"""Write a synthetic 2-timepoint FLAIR-like pair for smoke-testing a deployed
endpoint without sending patient data anywhere.

    python scripts/make_smoketest_pair.py --out smoketest

Then:
    python vertex/test_endpoint.py --project P --bucket B --endpoint-id E \
        --case-id smoketest \
        --tp1 smoketest/synthetic_tp1.nii.gz --tp2 smoketest/synthetic_tp2.nii.gz

**What this does and does not tell you.** It exercises the deployment
plumbing end to end: GCS download, preprocessing, sliding-window inference,
MC-dropout, NIfTI writing with the resampled affine, GCS upload, and the JSON
response shape. A 200 with a sane-looking body means the endpoint works.

It tells you **nothing about model quality**. These are ellipsoids with bright
blobs in them, not brains; whatever mask comes back is not a clinical result
and must never be shown as one. Judge the model on the validation numbers in
docs/MODEL.md, never on this.

Why it exists: the MSSEG-2 data is DUA-restricted, so pushing real scans into
a cloud project (particularly someone else's) is a data-sharing decision.
This lets the deployment be verified before that decision has to be made.
"""
import argparse
import os

import numpy as np
import nibabel as nib

SHAPE = (96, 96, 96)


def _brain_mask(shape):
    yy, xx, zz = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = [s // 2 for s in shape]
    return (yy, xx, zz), (((yy - c[0]) ** 2 / 40 ** 2 +
                           (xx - c[1]) ** 2 / 38 ** 2 +
                           (zz - c[2]) ** 2 / 42 ** 2) < 1)


def _add_blobs(img, grid, brain, centres, radii, gain):
    yy, xx, zz = grid
    for c, r in zip(centres, radii):
        blob = ((yy - c[0]) ** 2 + (xx - c[1]) ** 2 + (zz - c[2]) ** 2) < r ** 2
        img[blob & brain] += gain


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="smoketest")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    grid, brain = _brain_mask(SHAPE)

    base = rng.normal(500, 80, SHAPE).astype(np.float32)
    base[brain] += 600

    # Shared chronic lesions present at both timepoints, then a few that are
    # new at tp2 - the structure the model was trained to key on.
    shared = [[int(rng.integers(25, s - 25)) for s in SHAPE] for _ in range(6)]
    new_at_tp2 = [[int(rng.integers(25, s - 25)) for s in SHAPE] for _ in range(3)]
    radii = list(rng.integers(2, 5, size=9))

    tp1 = base.copy()
    _add_blobs(tp1, grid, brain, shared, radii[:6], 900)

    tp2 = base.copy()
    _add_blobs(tp2, grid, brain, shared, radii[:6], 900)
    _add_blobs(tp2, grid, brain, new_at_tp2, radii[6:], 900)

    # Identity affine = 1mm isotropic, already effectively RAS, so the
    # pipeline's Orientationd/Spacingd become no-ops on it.
    affine = np.eye(4)
    for name, vol in (("synthetic_tp1", tp1), ("synthetic_tp2", tp2)):
        path = os.path.join(args.out, f"{name}.nii.gz")
        nib.save(nib.Nifti1Image(vol, affine), path)
        print(f"wrote {path} ({os.path.getsize(path)/1e6:.1f}MB, {SHAPE})")

    print(f"{len(shared)} shared lesions, {len(new_at_tp2)} new at tp2")
    print("Plumbing test only - this is not a brain, and the mask it returns "
          "is not a clinical result.")


if __name__ == "__main__":
    main()
