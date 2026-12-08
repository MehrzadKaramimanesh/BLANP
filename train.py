#!/usr/bin/env python3
"""
BLANP training entry point.

Usage
-----
    python train.py --config configs/cifar10_cnn_noise.yaml
    python train.py --config configs/cifar10_cnn_exact.yaml
    python train.py --config configs/mnist_mlp_noise.yaml

Any config field can be overridden on the command line, e.g.
    python train.py --config configs/cifar10_cnn_noise.yaml --num_epochs 100 --batch_size 256
"""

import argparse
import ast
import torch

from blanp import BLANPNet, build_estimator, build_loaders, dataset_meta
from blanp.engine import train


def load_config(path):
    try:
        import yaml
        with open(path) as f:
            return yaml.safe_load(f)
    except ImportError:
        raise SystemExit("PyYAML is required: pip install pyyaml")


def apply_overrides(cfg, pairs):
    """--key value overrides; dotted keys reach nested dicts (optim.lr_head)."""
    for key, val in pairs:
        try:
            val = ast.literal_eval(val)   # int/float/bool/list when possible
        except (ValueError, SyntaxError):
            pass                          # keep as string
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args, rest = ap.parse_known_args()

    # remaining args parsed as --key value pairs
    overrides = []
    it = iter(rest)
    for tok in it:
        if tok.startswith("--"):
            overrides.append((tok[2:], next(it)))
    cfg = apply_overrides(load_config(args.config), overrides)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    # fill in dataset-dependent dimensions so configs stay dataset-agnostic
    ch, hw, in_dim = dataset_meta(cfg.get("dataset", "cifar10"))
    cfg.setdefault("num_classes", 10)
    if cfg["arch"] == "cnn":
        cfg.setdefault("in_channels", ch)
        cfg.setdefault("input_hw", hw)
    else:
        cfg.setdefault("in_dim", in_dim)

    net = BLANPNet(cfg, device)
    est = build_estimator(cfg, device)
    train_loader, test_loader = build_loaders(cfg)

    print("=" * 70)
    print(f"BLANP  |  arch={cfg['arch']}  estimator={cfg.get('estimator','noise')}  "
          f"dataset={cfg.get('dataset','cifar10')}")
    print(f"device={device}  layers={net.num_layers}  epochs={cfg.get('num_epochs')}")
    print("=" * 70)

    train(net, est, train_loader, test_loader, cfg, device)


if __name__ == "__main__":
    main()
