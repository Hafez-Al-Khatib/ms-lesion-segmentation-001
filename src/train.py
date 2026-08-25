"""Training entry point for MSSEG-2 2-timepoint longitudinal segmentation.

    python -m src.train --config configs/config.yaml
"""
import os
import argparse

import torch
from torch.amp import autocast, GradScaler
from monai.data import decollate_batch
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete
from monai.inferers import sliding_window_inference

from .config import load_config, add_common_args, apply_overrides
from .data import build_loaders
from .model import build_model, build_loss


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg = apply_overrides(load_config(args.config), args)
    tcfg = cfg["training"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = tcfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    print(f"[train] device={device} out_dir={out_dir}")

    train_loader, val_loader = build_loaders(cfg)
    model = build_model(cfg).to(device)
    loss_fn = build_loss()
    
    opt = torch.optim.AdamW(
        model.parameters(), 
        lr=tcfg["lr"], 
        weight_decay=tcfg["weight_decay"]
    )
    
    amp_enabled = tcfg.get("amp", True) and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=amp_enabled)

    out_channels = cfg["model"]["out_channels"]
    dice_metric = DiceMetric(include_background=False, reduction="mean")
    post_pred = AsDiscrete(argmax=True, to_onehot=out_channels)
    post_label = AsDiscrete(to_onehot=out_channels)

    start_epoch, best_dice = 0, -1.0
    resume_ckpt = None
    if tcfg.get("resume") and os.path.exists(tcfg["resume"]):
        resume_ckpt = torch.load(tcfg["resume"], map_location=device)
        model.load_state_dict(resume_ckpt["model"])
        opt.load_state_dict(resume_ckpt["opt"])
        start_epoch, best_dice = resume_ckpt["epoch"] + 1, resume_ckpt["best_dice"]
        # Fresh-start the best-dice tracking when this is a deliberate restart
        # under a changed recipe: otherwise the previous run's lucky peak
        # blocks the new run from ever saving a checkpoint.
        if getattr(args, "reset_best", False):
            best_dice = -1.0
            print("[train] reset best_dice tracking for new training recipe")
        print(f"[train] resumed from epoch {start_epoch}")

    # Cosine-anneal the LR to ~0 across THIS run's remaining epochs (built
    # after the resume block so T_max covers exactly the epochs about to be
    # run, not the cumulative epoch counter). Training previously used a
    # constant 1e-4 for 400+ epochs, which is why validation dice oscillated
    # wildly (0.25 <-> 0.53 between consecutive checkpoints) instead of
    # settling - meaning "best" checkpoint selection was largely picking a
    # lucky peak of that noise rather than a genuinely better model.
    span = max(1, tcfg["epochs"] - start_epoch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=span, eta_min=tcfg["lr"] * 0.01)
    if resume_ckpt is not None and "sched" in resume_ckpt and not getattr(args, "reset_best", False):
        sched.load_state_dict(resume_ckpt["sched"])
    print(f"[train] cosine LR schedule over {span} epochs "
          f"({tcfg['lr']:.1e} -> {tcfg['lr']*0.01:.1e})")

    for epoch in range(start_epoch, tcfg["epochs"]):
        model.train()
        epoch_loss, n = 0.0, 0
        
        for batch in train_loader:
            # x shape: [B, 2, H, W, D] (stacked TP1 + TP2)
            x = batch["image"].to(device).float()
            y = batch["label"].to(device).long()
            
            opt.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(x)
                loss = loss_fn(logits, y)
                
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            
            epoch_loss += loss.item()
            n += 1
            
        sched.step()
        print(f"[epoch {epoch}] train_loss={epoch_loss / max(n, 1):.4f} "
              f"lr={opt.param_groups[0]['lr']:.2e}")

        # Validation
        if (epoch + 1) % tcfg["val_interval"] == 0 or epoch == tcfg["epochs"] - 1:
            model.eval()
            dice_metric.reset()
            
            with torch.no_grad():
                for batch in val_loader:
                    x = batch["image"].to(device).float()
                    y = batch["label"].to(device).long()
                    
                    with autocast(device_type=device.type, enabled=amp_enabled):
                        logits = sliding_window_inference(
                            inputs=x,
                            roi_size=tcfg["patch_size"],
                            sw_batch_size=cfg["inference"]["sw_batch_size"],
                            predictor=model,
                            overlap=cfg["inference"]["overlap"]
                        )
                    
                    # Decollate the batch before post-processing: AsDiscrete's
                    # argmax operates per-sample (dim=0 = channel), not on a
                    # batched [B,C,H,W,D] tensor (dim=0 would be batch there).
                    val_preds = [post_pred(i) for i in decollate_batch(logits)]
                    val_labels = [post_label(i) for i in decollate_batch(y)]

                    dice_metric(y_pred=val_preds, y=val_labels)
                    
            dice = dice_metric.aggregate().item()
            print(f"[epoch {epoch}] val_dice={dice:.4f}")
            
            ckpt = {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": epoch,
                "best_dice": max(dice, best_dice),
                "config": cfg,
            }
            torch.save(ckpt, os.path.join(out_dir, "last.pt"))
            
            if dice > best_dice:
                best_dice = dice
                torch.save(ckpt, os.path.join(out_dir, "best.pt"))
                print(f"[epoch {epoch}] new best -> {out_dir}/best.pt")

    print(f"[done] best val dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()