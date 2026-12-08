"""Smoke test: run every (arch x estimator) combo one step on synthetic data,
plus eval, to verify shapes and the local-update math. No dataset download."""
import sys, torch
import os,sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blanp import BLANPNet, build_estimator
from blanp.engine import train_step, evaluate

device = torch.device("cpu")
torch.manual_seed(0)

def fake_loader(arch, n=64, bs=32):
    batches = []
    for _ in range(n // bs):
        if arch == "cnn":
            x = torch.randn(bs, 3, 32, 32)
        else:
            x = torch.randn(bs, 1, 28, 28)
        y = torch.randint(0, 10, (bs,))
        batches.append((x, y))
    return batches

base = dict(num_classes=10, ema_beta=0.99, K=4,
            optim=dict(lr_backbone=0.05, lr_fc=0.05, lr_head=0.025, lr_cls=0.025,
                       wd_backbone=1e-4, wd_fc=1e-4, wd_head=1e-4, head_max_norm=10.0),
            noise=dict(sigma_backbone=0.02, sigma_cls=0.02, sigma_fc=0.02, sigma_head=0.1))

cnn_arch = dict(arch="cnn", in_channels=3, input_hw=32,
                conv_channels=[64, 64, 128], pool_after=[True, True, True],
                conv_kernel=3, conv_padding=1, cls_pool_p=4, fc_dim=1024)
mlp_arch = dict(arch="mlp", in_dim=784, hidden_sizes=[512, 512, 512])

for arch, extra in [("cnn", cnn_arch), ("mlp", mlp_arch)]:
    for est_kind in ["noise", "exact"]:
        cfg = {**base, **extra, "estimator": est_kind, "affine_bn": est_kind == "exact"}
        net = BLANPNet(cfg, device)
        est = build_estimator(cfg, device)
        loader = fake_loader(arch)
        W0 = net.W[0].clone()
        for x, y in loader:
            train_step(net, est, x, y)
        acc, locs = evaluate(net, loader, device)
        changed = not torch.allclose(W0, net.W[0])
        finite = torch.isfinite(net.W[0]).all().item() and torch.isfinite(net.W_head).all().item()
        print(f"{arch:3} {est_kind:5} | head_acc={acc:.3f}  critics={[round(a,3) for a in locs]}  "
              f"W0_updated={changed}  finite={finite}")
        assert changed, f"{arch}/{est_kind}: backbone did not update"
        assert finite, f"{arch}/{est_kind}: non-finite weights"

print("\nALL COMBINATIONS OK")
