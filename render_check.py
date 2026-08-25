"""Verify the rendering fixes without running the model.

Reuses the already-saved prediction / uncertainty volumes (their array
contents are correct - only the affine metadata was wrong, which is fixed
separately) and re-renders them through the current render.py, so this is a
pure test of the visualization layer.
"""
import sys, base64
sys.path.insert(0, ".")
import numpy as np
import nibabel as nib
from src.config import load_config
from src.infer import preprocess
from webapp.render import render_result_images

CASE = sys.argv[1] if len(sys.argv) > 1 else "016"
cfg = load_config("configs/config.yaml")

img = preprocess([f"data/images/{CASE}_tp1.nii.gz",
                  f"data/images/{CASE}_tp2.nii.gz"], cfg)
flair = img[0].numpy()
mask = nib.load(f"explain/{CASE}_pred.nii.gz").get_fdata().astype(np.uint8)
unc = nib.load(f"explain/{CASE}_uncertainty.nii.gz").get_fdata().astype(np.float32)

print(f"case {CASE}: flair {flair.shape} mask {mask.shape} ({int(mask.sum())} vox) unc {unc.shape}")
imgs = render_result_images(flair, mask, unc)
print("slices chosen:", imgs["slice_indices"])

for kind in ["mask", "uncertainty"]:
    for i, b64 in enumerate(imgs[kind]):
        out = f"render_check_{CASE}_{kind}_{i}.png"
        with open(out, "wb") as f:
            f.write(base64.b64decode(b64))
print("wrote PNGs")
print("RENDER CHECK OK")
