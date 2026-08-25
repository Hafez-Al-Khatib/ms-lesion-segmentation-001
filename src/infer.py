"""Inference entry point: sliding-window segmentation of one or more cases.

    python -m src.infer --config configs/config.yaml \
        --checkpoint runs/best.pt --input 013 --out preds/

--input is a case ID matching data_root/images/<id>_tp1/_tp2.nii.gz (the
same 2-timepoint pairing find_cases() uses for training). Omit --input to
run inference on every case under data_root.
"""
import os
import argparse

import torch
import nibabel as nib
import numpy as np
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    NormalizeIntensityd, EnsureTyped,
)

from .config import load_config
from .data import find_cases
from .model import build_model

# Voxel-wise MC-dropout std below this is numerical noise, not real model
# disagreement: measured on a real case, ~99.9% of voxels sit near 1e-6 with
# a handful of genuine values reaching ~0.43. Any count or overlay built from
# the uncertainty map has to be thresholded here, or the noise floor
# dominates it completely. Defined once, next to where uncertainty is
# produced, so the local web tool and the Vertex endpoint report the same
# number for the same volume.
UNC_MIN_SHOW = 0.02


def _enable_mc_dropout(model):
    """Put only Dropout layers into train mode (for MC-dropout stochasticity
    at inference time), leaving BatchNorm and everything else in eval mode.

    Calling model.train() wholesale (as this used to do) also re-enables
    BatchNorm's running-stats updates. A single inference forward pass then
    updates running_mean/running_var using that one sample's batch
    statistics, permanently drifting them away from the trained checkpoint's
    values. In a short-lived CLI process this is invisible (the process
    exits right after), but in a long-lived server that loads the model once
    and reuses it across requests (webapp/app.py, vertex/serve.py), it
    silently corrupts every subsequent prediction - confirmed empirically:
    one mc_dropout=True request changed the plain mask prediction on every
    later request in that process, with mc_dropout off or on.
    """
    for m in model.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d, torch.nn.Dropout3d)):
            m.train()


def preprocess(image_paths, cfg):
    # Must mirror the val_transforms preprocessing in data.py exactly
    # (same intensity normalization, spacing, orientation) - the model was
    # trained on z-scored inputs, not raw or min-max-scaled intensities.
    tf = Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        EnsureTyped(keys=["image"]),
    ])
    return tf({"image": image_paths})["image"]


@torch.no_grad()
def predict_volume(model, image, cfg, device, mc_dropout=False):
    """Returns (lesion_prob [1,H,W,D], uncertainty [1,H,W,D] or None)."""
    x = image.unsqueeze(0).to(device).float()
    roi = cfg["training"]["patch_size"]
    sw = cfg["inference"]["sw_batch_size"]
    ov = cfg["inference"]["overlap"]

    logits = sliding_window_inference(x, roi, sw, model, overlap=ov)
    prob = torch.softmax(logits, dim=1)[0, 1:2].cpu()

    unc = None
    if mc_dropout:
        n = cfg["interpretability"]["mc_samples"]
        _enable_mc_dropout(model)  # dropout only - NOT model.train(), see docstring above
        probs = []
        for _ in range(n):
            l = sliding_window_inference(x, roi, sw, model, overlap=ov)
            probs.append(torch.softmax(l, dim=1)[0, 1:2])
        unc = torch.stack(probs).std(dim=0).cpu()
        model.eval()
    return prob, unc


def resampled_affine(image):
    """Affine matching the array preprocess() actually returns.

    Do NOT use the input file's own affine for saving predictions: the
    pipeline reorients to RAS and resamples to 1mm, so the output array is a
    different shape and spacing than the file on disk (e.g. 365x256x256 at
    0.5x0.977x0.977mm in -> 183x250x250 at 1mm out). Tagging the output with
    the *input* affine claims 0.5mm voxels for 1mm data, so a viewer overlays
    the mask at the wrong anatomical location and the wrong size. MONAI's
    MetaTensor tracks the updated affine through those transforms, so this is
    the geometrically correct one to write.
    """
    return np.asarray(image.affine)


def resolve_cases(args, cfg):
    """Return list of (case_id, image_paths) for --input, or all cases if omitted."""
    all_cases = find_cases(cfg["data"]["data_root"])
    by_id = {os.path.basename(c["label"]).split(".nii")[0]: c["image"] for c in all_cases}
    if args.input:
        if args.input not in by_id:
            raise FileNotFoundError(
                f"Case '{args.input}' not found under {cfg['data']['data_root']}/images. "
                f"Available: {sorted(by_id)}"
            )
        return [(args.input, by_id[args.input])]
    return list(by_id.items())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", default=None,
                    help="case ID (e.g. 013). Omit to run every case in data_root.")
    p.add_argument("--out", default="preds")
    p.add_argument("--mc_dropout", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[infer] loaded {args.checkpoint} (epoch {ckpt.get('epoch')})")

    cases = resolve_cases(args, cfg)
    os.makedirs(args.out, exist_ok=True)
    thr = cfg["inference"]["threshold"]

    for stem, image_paths in cases:
        image = preprocess(image_paths, cfg)
        prob, unc = predict_volume(model, image, cfg, device, args.mc_dropout)
        mask = (prob > thr).numpy().astype(np.uint8)
        affine = resampled_affine(image)
        nib.save(nib.Nifti1Image(mask[0], affine),
                 os.path.join(args.out, f"{stem}_pred.nii.gz"))
        if unc is not None:
            nib.save(nib.Nifti1Image(unc.numpy()[0].astype(np.float32), affine),
                     os.path.join(args.out, f"{stem}_uncertainty.nii.gz"))
        print(f"[infer] {stem}: {int(mask.sum())} lesion voxels -> {args.out}/")


if __name__ == "__main__":
    main()
