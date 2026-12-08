"""Training / evaluation loop shared by every config."""

import time
import torch


@torch.no_grad()
def evaluate(net, loader, device):
    """Head accuracy and per-layer critic accuracy on `loader`."""
    correct = 0
    local_correct = [0] * net.num_layers
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        acts = net.forward(x, training=False)
        correct += (net.head_logits(acts[-1]).argmax(1) == y).sum().item()
        for l in range(net.num_layers):
            pred = net.critic_logits(l, acts[l + 1]).argmax(1)
            local_correct[l] += (pred == y).sum().item()
        total += y.size(0)
    return correct / total, [c / total for c in local_correct]


def train_step(net, est, x, y):
    """One BLANP step: a single forward pass, then local updates per layer."""
    acts = net.forward(x, training=True)
    for l in range(net.num_layers):
        est.update_backbone(net, l, acts[l], y)
        est.update_critic(net, l, acts[l + 1], y)
    est.update_fc(net, acts[-1], y)
    est.update_head(net, acts[-1], y)


def train(net, est, train_loader, test_loader, cfg, device):
    epochs = cfg.get("num_epochs", 500)
    decay_at = set(cfg.get("lr_decay_epochs", []))
    decay_factor = cfg.get("lr_decay_factor", 0.7)
    save_path = cfg.get("save_path", "blanp_checkpoint.pth")

    header = f"{'Ep':<5}{'Train%':>8}{'Test%':>8}{'Best%':>8}  critics...  {'t':>6}"
    print(header)
    print("-" * len(header))

    best = 0.0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        if epoch in decay_at:
            est.decay_lr(decay_factor)
            print(f">>> LR decay x{decay_factor} at epoch {epoch}")

        tr_correct = tr_total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            train_step(net, est, x, y)
            with torch.no_grad():
                acts = net.forward(x, training=True)
                tr_correct += (net.head_logits(acts[-1]).argmax(1) == y).sum().item()
                tr_total += y.size(0)

        tr = tr_correct / tr_total
        te, locs = evaluate(net, test_loader, device)
        best = max(best, te)
        crit = "  ".join(f"{a*100:5.1f}" for a in locs)
        print(f"{epoch:<5}{tr*100:8.2f}{te*100:8.2f}{best*100:8.2f}  {crit}  "
              f"{time.time()-t0:5.1f}s")

        if epoch % cfg.get("save_every", 20) == 0 or epoch == epochs:
            ckpt = net.state_dict()
            ckpt.update({"epoch": epoch, "best_test": best, "cfg": cfg})
            torch.save(ckpt, save_path)

    print(f"\nDone. Best test accuracy: {best*100:.3f}%")
    return best
