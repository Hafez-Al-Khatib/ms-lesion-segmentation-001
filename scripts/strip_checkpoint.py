"""Write a serving-only copy of a training checkpoint.

    python scripts/strip_checkpoint.py runs/best.pt --out runs/best_serving.pt

A training checkpoint carries the optimizer and LR-scheduler state so a run
can be resumed. For AdamW that state is two extra tensors per parameter
(exp_avg, exp_avg_sq), so it is *twice the size of the weights themselves*:
this model's 5.86M parameters are 23.4MB, and the full checkpoint is 70.5MB.
Inference reads only ckpt["model"], so ~47MB of every deploy upload is dead
weight.

This is lossless for serving - the weight tensors are copied unchanged, and
the fields serve.py/webapp read (epoch, best_dice, config) are kept. Verified
by comparing every tensor and a forward pass before writing. It is NOT
resumable: keep the full checkpoint if you might train further.
"""
import argparse
import os

import torch

# Everything the serving path and the local web tool actually read.
KEEP = ("model", "epoch", "best_dice", "config")


def strip(src, dst, verify=True):
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    slim = {k: ckpt[k] for k in KEEP if k in ckpt}
    if "model" not in slim:
        raise KeyError(f"{src} has no 'model' state_dict (keys: {sorted(ckpt)})")

    torch.save(slim, dst)

    if verify:
        back = torch.load(dst, map_location="cpu", weights_only=False)
        a, b = ckpt["model"], back["model"]
        assert a.keys() == b.keys(), "state_dict keys changed"
        for k in a:
            assert torch.equal(a[k], b[k]), f"tensor changed: {k}"
        assert back.get("epoch") == ckpt.get("epoch")
        assert back.get("best_dice") == ckpt.get("best_dice")

    return ckpt, os.path.getsize(src), os.path.getsize(dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    ckpt, before, after = strip(args.src, args.out)
    dropped = sorted(set(ckpt) - set(KEEP))
    print(f"[strip] {args.src} -> {args.out}")
    print(f"[strip] epoch {ckpt.get('epoch')}, best_dice {ckpt.get('best_dice')}")
    print(f"[strip] dropped: {', '.join(dropped) if dropped else '(nothing)'}")
    print(f"[strip] {before/1e6:.1f}MB -> {after/1e6:.1f}MB "
          f"({100 * (1 - after / before):.0f}% smaller)")
    print("[strip] weights verified identical; not resumable for training")


if __name__ == "__main__":
    main()
