"""Config loading + CLI override helpers shared by all entry points."""
import argparse
import yaml


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--model", default=None, choices=["attention_unet", "segresnet"])
    parser.add_argument("--resume", default=None)
    parser.add_argument("--reset_best", action="store_true",
                        help="restart best-checkpoint tracking and the LR schedule "
                             "(use when resuming under a changed training recipe)")
    return parser


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """CLI args override yaml values when provided."""
    if getattr(args, "data_root", None):
        cfg["data"]["data_root"] = args.data_root
    if getattr(args, "out_dir", None):
        cfg["training"]["out_dir"] = args.out_dir
    if getattr(args, "epochs", None):
        cfg["training"]["epochs"] = args.epochs
    if getattr(args, "batch_size", None):
        cfg["training"]["batch_size"] = args.batch_size
    if getattr(args, "lr", None):
        cfg["training"]["lr"] = args.lr
    if getattr(args, "model", None):
        cfg["model"]["name"] = args.model
    if getattr(args, "resume", None):
        cfg["training"]["resume"] = args.resume
    return cfg
