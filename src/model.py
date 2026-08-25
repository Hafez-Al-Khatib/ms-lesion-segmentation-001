"""Model factory: 3D Attention U-Net (default) or SegResNet.

Attention U-Net = the original repo's 3D U-Net + attention gates on the skip
connections (Oktay et al., 2018). The gate responses are hookable, which gives
us attention maps for interpretability without any extra machinery.
"""
import torch.nn as nn
from monai.networks.nets import AttentionUnet, SegResNet
from monai.losses import DiceFocalLoss


def build_model(cfg: dict) -> nn.Module:
    m = cfg["model"]
    if m["name"] == "attention_unet":
        return AttentionUnet(
            spatial_dims=3,
            in_channels=m["in_channels"],
            out_channels=m["out_channels"],
            channels=m["channels"],
            strides=m["strides"],
            dropout=m["dropout"],
        )
    if m["name"] == "segresnet":
        return SegResNet(
            spatial_dims=3,
            in_channels=m["in_channels"],
            out_channels=m["out_channels"],
            dropout_prob=m["dropout"],
        )
    raise ValueError(f"unknown model: {m['name']}")


def build_loss():
    # Dice handles the extreme class imbalance (lesions << 1% of voxels);
    # focal keeps hard negative voxels honest. Unweighted, both terms still
    # let the model minimize loss by collapsing to all-background (observed
    # in training: val_dice stuck at 0.0 for 6 straight checkpoints, model
    # swinging between wildly over- and under-predicting). `weight` upweights
    # the lesion channel (index 1) in both the dice and focal terms so a
    # missed lesion voxel costs far more than a missed background voxel -
    # some patients have as few as ~40 lesion voxels out of >10M total, so
    # even a large ratio here is conservative relative to the true imbalance.
    return DiceFocalLoss(sigmoid=True, to_onehot_y=True,
                         lambda_dice=1.0, lambda_focal=1.0,
                         weight=[1.0, 25.0])
