"""Interpretability: Grad-CAM++, attention-gate maps, MC-dropout uncertainty.

    python -m src.interpret --config configs/config.yaml \
        --checkpoint runs/best.pt --input /path/to/case_flair.nii.gz --out explain/

Outputs per case:
  <case>_gradcam.nii.gz        3D Grad-CAM++ heatmap (NIfTI, same affine)
  <case>_attention_L*.nii.gz   attention-gate response maps per decoder level
  <case>_uncertainty.nii.gz    MC-dropout voxel-wise std
  <case>_overlay.png           axial mosaic: FLAIR | Grad-CAM++ | uncertainty
"""
import os
import argparse

import matplotlib
# Force the non-interactive Agg backend before pyplot picks a default: we
# only ever save figures to disk, never display them, and the default GUI
# backend (Tk on Windows) is not thread-safe - it works when this runs as a
# standalone CLI script (main thread), but crashes or misbehaves when called
# from a web server request handler running off the main thread (as
# vertex/serve.py does for every /predict call).
matplotlib.use("Agg")

import torch
import torch.nn as nn
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import torch.nn.functional as F
from monai.visualize import GradCAMpp

from .config import load_config
from .model import build_model
from .infer import preprocess, predict_volume, resolve_cases, resampled_affine


class SegScoreWrapper(nn.Module):
    """GradCAM needs a scalar score. Sum of the *positive* lesion-channel
    logits (i.e. only voxels the model actually leans toward calling
    lesion), not a plain mean over the whole volume.

    A plain mean dilutes the gradient across the >99.9% of voxels that are
    background/skull/empty space, and in practice was dominated by conv
    boundary-padding artifacts at the volume edges rather than any real
    anatomy (visually confirmed: heatmap was a glow along the image border
    with no relation to the predicted lesion). Clamping to positive
    contributions before summing focuses Grad-CAM's gradient on what
    actually pushed the model toward a lesion call.
    """
    def __init__(self, model, class_idx=1):
        super().__init__()
        self.model = model
        self.class_idx = class_idx

    def forward(self, x):
        logits = self.model(x)          # (B, C, H, W, D)
        lesion_logit = logits[:, self.class_idx:self.class_idx + 1]
        # keep a class axis -> (B, 1): GradCAM expects classifier-like output
        return torch.relu(lesion_logit).sum(dim=(2, 3, 4))


class AttentionMapExtractor:
    """Hooks attention-gate modules (Attention U-Net) and stores their
    per-level response maps (mean over channels)."""
    def __init__(self, model):
        self.maps = {}
        self.handles = []
        for name, mod in model.named_modules():
            if name.endswith("attention"):
                self.handles.append(
                    mod.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def fn(_mod, _inp, out):
            feat = out[0] if isinstance(out, (tuple, list)) else out
            self.maps[name] = feat[0].mean(dim=0, keepdim=True).detach().cpu()  # (1,h,w,d)
        return fn

    def close(self):
        for h in self.handles:
            h.remove()


def upsample_to(vol: torch.Tensor, shape) -> torch.Tensor:
    return F.interpolate(vol.unsqueeze(0), size=shape,
                         mode="trilinear", align_corners=False)[0]


def downsample_for_explain(x: torch.Tensor, max_dim: int = 96, k: int = 8):
    """Downsample spatial dims (preserving aspect ratio) so the largest is
    at most max_dim, then round each dim to a multiple of k.

    Grad-CAM/attention-map extraction need one real, untiled forward+backward
    pass over the whole volume - unlike segmentation inference, which always
    tiles via sliding_window_inference at a fixed 64^3 patch size regardless
    of volume size. At full resolution (this dataset has cases up to
    512x512x176, ~44x more voxels than a 64^3 patch) that pass is
    prohibitively slow: measured on a mid-sized 183x250x250 case, a single
    Grad-CAM++ pass pinned the GPU at 100%/near-OOM for 5+ minutes without
    finishing. AttentionUnet's 3 downsampling levels (strides=[2,2,2]) also
    require dims divisible by 8 for a direct forward pass - arbitrary NIfTI
    dims (e.g. 365) aren't, so skip connections end up off-by-one where
    they're added/concatenated.

    Grad-CAM/attention maps are already a coarse, heavily-interpolated
    localization signal (see upsample_to below) - trading spatial precision
    here for tractable runtime doesn't meaningfully hurt them.

    Returns (resized_x, orig_shape) - orig_shape is for upsample_to() to
    restore full resolution afterward.
    """
    orig_shape = x.shape[-3:]
    scale = min(1.0, max_dim / max(orig_shape))
    target = tuple(max(k, round(s * scale / k) * k) for s in orig_shape)
    if tuple(orig_shape) == target:
        return x, orig_shape
    resized = F.interpolate(x, size=target, mode="trilinear", align_corners=False)
    return resized, orig_shape


def save_mosaic(flair, heat, unc, pred, out_png, n_slices=6):
    d = flair.shape[-1]
    idxs = np.linspace(d * 0.2, d * 0.8, n_slices).astype(int)
    rows, titles = [flair, heat, unc, pred], ["FLAIR", "Grad-CAM++", "Uncertainty", "Prediction"]
    fig, axes = plt.subplots(len(rows), n_slices, figsize=(2.2 * n_slices, 8.8))
    for r, (vol, title) in enumerate(zip(rows, titles)):
        for c, i in enumerate(idxs):
            sl = vol[0, :, :, i]
            axes[r, c].imshow(np.rot90(sl), cmap="gray" if r == 0 else "hot")
            axes[r, c].axis("off")
            if c == 0:
                axes[r, c].set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def run_explain(model, cfg, device, image, x, ref_affine, out_dir, stem, mc_dropout=True,
                 prob=None, unc=None):
    """Run Grad-CAM++, attention maps, MC-dropout uncertainty + prediction,
    and (optionally) the PNG mosaic for one preprocessed case, writing all
    outputs into out_dir. Shared by the CLI (main, below) and the Vertex AI
    serving endpoint (vertex/serve.py) so both use the exact same logic.

    If the caller already ran predict_volume() (e.g. to save the mask
    separately), pass its (prob, unc) here to skip recomputing it - MC-dropout
    uncertainty runs `mc_samples` extra forward passes and isn't cheap to redo.

    Returns a dict of the output paths actually written.
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = {}

    # Grad-CAM++ and the attention hooks below need a real forward pass over
    # the whole volume (not the fixed-size ROI patches sliding_window_inference
    # uses), so downsample to a size that's both fast and divisible by 8 (see
    # downsample_for_explain), then upsample the resulting maps back to the
    # original resolution before saving (so they still align with ref_affine).
    x_small, orig_shape = downsample_for_explain(x)

    # ---- Grad-CAM++ -------------------------------------------------------
    # Pick a deep conv layer by name substring (config: gradcam_layer) if it
    # actually matches one; otherwise fall back to the layer with the most
    # output channels, a reliable proxy for "the bottleneck" in a U-Net
    # regardless of exact internal naming - NOT conv_names[-1] (module
    # registration order), which for AttentionUnet is actually the final
    # 1x1x1 output head at full input resolution: hooking that one forces
    # backprop through the entire network to compute gradients for a
    # gigantic full-resolution tensor, which is what made this pathologically
    # slow before this fix.
    target = cfg["interpretability"]["gradcam_layer"]
    named_convs = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Conv3d)}
    inner = next((n for n in named_convs if target.split(".")[-1] in n),
                 max(named_convs, key=lambda n: named_convs[n].out_channels))
    # SegScoreWrapper holds the net as .model, so names get a "model." prefix
    layer_name = "model." + inner
    print(f"[gradcam++] target layer: {layer_name}")
    cam = GradCAMpp(nn_module=SegScoreWrapper(model), target_layers=layer_name)
    heat = cam(x=x_small)[0, 0].cpu()
    heat = upsample_to(heat.unsqueeze(0), orig_shape)[0]
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    gradcam_path = os.path.join(out_dir, f"{stem}_gradcam.nii.gz")
    nib.save(nib.Nifti1Image(heat.numpy().astype(np.float32), ref_affine), gradcam_path)
    paths["gradcam"] = gradcam_path

    # ---- attention-gate maps ----------------------------------------------
    att = AttentionMapExtractor(model)
    with torch.no_grad():
        _ = model(x_small)
    attention_paths = []
    for i, (name, amap) in enumerate(att.maps.items()):
        amap = upsample_to(amap, heat.shape)
        amap = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
        att_path = os.path.join(out_dir, f"{stem}_attention_L{i}.nii.gz")
        nib.save(nib.Nifti1Image(amap.numpy()[0].astype(np.float32), ref_affine), att_path)
        attention_paths.append(att_path)
    print(f"[attention] saved {len(att.maps)} gate map(s)")
    att.close()
    paths["attention"] = attention_paths

    # ---- MC-dropout uncertainty + prediction -------------------------------
    if prob is None:
        prob, unc = predict_volume(model, image, cfg, device, mc_dropout=mc_dropout)
    pred = (prob > cfg["inference"]["threshold"]).float()
    if unc is not None:
        unc_path = os.path.join(out_dir, f"{stem}_uncertainty.nii.gz")
        nib.save(nib.Nifti1Image(unc.numpy()[0].astype(np.float32), ref_affine), unc_path)
        paths["uncertainty"] = unc_path

    # ---- PNG mosaic ---------------------------------------------------------
    if cfg["interpretability"]["save_overlays"]:
        overlay_path = os.path.join(out_dir, f"{stem}_overlay.png")
        save_mosaic(image, heat.unsqueeze(0),
                    unc if unc is not None else torch.zeros_like(prob),
                    pred, overlay_path)
        paths["overlay"] = overlay_path

    return paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True, help="case ID (e.g. 013)")
    p.add_argument("--out", default="explain")
    args = p.parse_args()
    cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["model"])
    model.eval()

    stem, image_paths = resolve_cases(args, cfg)[0]
    image = preprocess(image_paths, cfg)
    x = image.unsqueeze(0).to(device).float()
    # affine of the resampled array we actually produce, not the input file's
    # (see resampled_affine in src/infer.py)
    affine = resampled_affine(image)

    run_explain(model, cfg, device, image, x, affine, args.out, stem, mc_dropout=True)
    print(f"[done] explanations in {args.out}/")


if __name__ == "__main__":
    main()
