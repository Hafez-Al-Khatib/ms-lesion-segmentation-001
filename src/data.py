"""Data loading pipeline for 2-timepoint MSSEG-2 longitudinal segmentation."""

import os
from glob import glob
from monai.data import Dataset, DataLoader
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    NormalizeIntensityd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandGaussianNoised,
    EnsureTyped,
    AsDiscreted,
)


def find_cases(data_root):
    img_dir = os.path.join(data_root, "images")
    lbl_dir = os.path.join(data_root, "labels")

    if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
        raise FileNotFoundError(f"Missing images or labels directory inside {data_root}")

    cases = []
    lbl_files = glob(os.path.join(lbl_dir, "*.nii*"))

    for lbl_path in lbl_files:
        filename = os.path.basename(lbl_path)
        cid = filename.split(".nii")[0].replace("_label", "")

        tp1_matches = glob(os.path.join(img_dir, f"{cid}_tp1.nii*"))
        tp2_matches = glob(os.path.join(img_dir, f"{cid}_tp2.nii*"))

        # Pair TP1 + TP2 as a list (MONAI automatically stacks these into a 2-channel tensor)
        if tp1_matches and tp2_matches:
            cases.append({
                "image": [tp1_matches[0], tp2_matches[0]],
                "label": lbl_path
            })
        else:
            # Fallback for single timepoint dataset format
            single_img = glob(os.path.join(img_dir, f"{cid}.nii*"))
            if single_img:
                cases.append({
                    "image": single_img[0],
                    "label": lbl_path
                })

    if not cases:
        raise FileNotFoundError(
            f"No image/label pairs under {img_dir} and {lbl_dir}. "
            "Please run prepare_msseg.py first."
        )

    print(f"[data] Found {len(cases)} case pairs in {data_root}")
    return cases


def build_loaders(cfg):
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    data_root = data_cfg["data_root"]

    cases = find_cases(data_root)

    val_split = data_cfg.get("val_split", 0.2)
    val_size = max(1, int(len(cases) * val_split))
    train_files, val_files = cases[val_size:], cases[:val_size]

    train_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        # 1. Force labels into clean binary format (0 = background, 1 = lesion)
        AsDiscreted(keys=["label"], threshold=0.5),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        # 2. Heavily oversample patches containing lesions
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=cfg["training"]["patch_size"],
            pos=train_cfg.get("pos_neg_ratio", 3),
            neg=1,
            num_samples=train_cfg.get("samples_per_volume", 4),
        ),
        # 3. Augmentation. Applied AFTER cropping so it runs on cheap 64^3
        # patches rather than full volumes. This pipeline previously had NO
        # augmentation at all, which with only 32 training cases is the main
        # reason the model generalized poorly - measured per-case validation
        # dice ranged 0.12-0.76, and it invented 151 lesion voxels on a case
        # with no lesions at all. Geometric transforms apply to image+label
        # together; intensity transforms are image-only (a label must not be
        # perturbed by intensity noise).
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        RandRotate90d(keys=["image", "label"], prob=0.3, max_k=3),
        RandScaleIntensityd(keys=["image"], factors=0.15, prob=0.5),
        RandShiftIntensityd(keys=["image"], offsets=0.15, prob=0.5),
        RandGaussianNoised(keys=["image"], prob=0.2, std=0.02),
        EnsureTyped(keys=["image", "label"]),
    ])

    val_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        # Ensure validation targets are also binarized
        AsDiscreted(keys=["label"], threshold=0.5),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        EnsureTyped(keys=["image", "label"]),
    ])

    train_ds = Dataset(data=train_files, transform=train_transforms)
    val_ds = Dataset(data=val_files, transform=val_transforms)

    num_workers = train_cfg.get("num_workers", 2)
    # Keep worker processes alive across epochs instead of respawning them
    # each time: on this machine each worker's own `import monai` pulls in
    # a slow tensorflow/keras probe chain (~60-90s), which would otherwise
    # be paid every single epoch instead of once.
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg.get("batch_size", 2),
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=persistent,
        # Bound how much each worker buffers ahead. The default (2 batches
        # per worker) means several full-resolution volumes in flight at
        # once, and headroom here is only ~9GB; 1 keeps the pipeline fed
        # without stacking up large volumes.
        **({"prefetch_factor": 1} if num_workers > 0 else {}),
    )
    # Validation loads FULL volumes (no patch cropping) - some cases here are
    # 2x256x448x512 float32 = 448MB for the raw load alone, before resampling.
    # Giving this loader its own persistent workers kept two extra processes
    # resident holding volumes of that size between validations (which only
    # run every val_interval epochs), and that is what exhausted RAM and
    # killed training mid-run twice: "Unable to allocate 448 MiB ... ->
    # DataLoader worker exited unexpectedly". Loading validation in the main
    # process costs nothing extra here (no worker spawn, and the parent has
    # already paid the monai import) and removes the leak entirely.
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader