"""
Two layer-local parameter updates, both strictly forward-only and local:

  * NoiseEstimator  -- BLANP (zeroth-order / antithetic node perturbation).
                       No backward graph at all; each layer is probed with a
                       symmetric +/- perturbation and scored by its frozen
                       EMA critic.

  * ExactEstimator  -- BLANP-Exact. Replaces the noisy probe with an exact
                       single-layer gradient obtained by autograd on a
                       detached input (stop-gradient at the layer boundary),
                       so memory still stays O(1) in depth.

Both expose the same interface so train.py is agnostic:

    est.update_backbone(net, l, h_in, y)      # layer l of the backbone
    est.update_critic (net, l, h_l, y)        # critic attached to layer l
    est.update_fc     (net, h_last, y)        # optional FC projection (CNN)
    est.update_head   (net, h_last, y)
"""

import torch
import torch.nn.functional as F


def _ce_none(logits, y):
    return F.cross_entropy(logits, y, reduction="none")


# =====================================================================
#  BLANP  --  antithetic node perturbation (zeroth order, no backward)
# =====================================================================
class NoiseEstimator:
    def __init__(self, cfg, device):
        self.device = device
        self.K = cfg.get("K", 16)                 # perturbations per update
        self.s_clip = cfg.get("s_clip", 10.0)
        self.eps = cfg.get("eps", 1e-8)
        self.ema_beta = cfg.get("ema_beta", 0.99)

        o = cfg["optim"]
        self.lr_bb = o["lr_backbone"]
        self.lr_fc = o.get("lr_fc", o["lr_backbone"])
        self.lr_head = o["lr_head"]
        self.lr_cls = o["lr_cls"]
        self.wd_bb = o.get("wd_backbone", 0.0)
        self.wd_fc = o.get("wd_fc", 0.0)
        self.wd_head = o.get("wd_head", 0.0)
        self.head_max_norm = o.get("head_max_norm", 0.0)

        n = cfg["noise"]
        self.sigma_bb = n["sigma_backbone"]
        self.sigma_cls = n["sigma_cls"]
        self.sigma_fc = n.get("sigma_fc", n["sigma_cls"])
        self.sigma_head = n.get("sigma_head", n["sigma_cls"])

    def decay_lr(self, factor):
        self.lr_bb *= factor
        self.lr_fc *= factor
        self.lr_head *= factor
        self.lr_cls *= factor

    # ---- backbone layer l (perturb pre-activations, score via EMA critic) ----
    @torch.no_grad()
    def update_backbone(self, net, l, h_in, y):
        if net.arch == "cnn":
            self._update_conv(net, l, h_in, y)
        else:
            self._update_linear(net, l, h_in, y)

    @torch.no_grad()
    def _update_conv(self, net, l, h_in, y):
        B = h_in.size(0)
        K, sigma = self.K, self.sigma_bb
        a_clean = F.conv2d(h_in, net.W[l], net.b[l], padding=net.pad)

        # frozen running stats during perturbation so BN can't absorb the noise
        rm = net.bn_mean[l].view(1, -1, 1, 1)
        rv = net.bn_var[l].view(1, -1, 1, 1)
        inv_std = 1.0 / (rv + net.bn_eps).sqrt()
        g = net.bn_gamma[l].view(1, -1, 1, 1) if net.bn_gamma[l] is not None else 1.0
        bb = net.bn_beta[l].view(1, -1, 1, 1) if net.bn_beta[l] is not None else 0.0

        def bn_act(a):
            h = F.relu(g * ((a - rm) * inv_std) + bb)
            return F.max_pool2d(h, 2) if net.pool_after[l] else h

        eps = torch.randn(K, *a_clean.shape, device=self.device) * sigma     # (K,B,C,H,W)
        a_exp = a_clean.repeat(K, 1, 1, 1)
        h_plus = bn_act(a_exp + eps.view(K * B, *a_clean.shape[1:]))
        h_minus = bn_act(a_exp - eps.view(K * B, *a_clean.shape[1:]))
        y_exp = y.repeat(K)
        dL = (_ce_none(net.critic_logits(l, h_plus, ema=True), y_exp)
              - _ce_none(net.critic_logits(l, h_minus, ema=True), y_exp)).view(K, B)
        da = 2.0 * eps
        norm_sq = da.pow(2).mean(dim=[2, 3, 4]).clamp(min=self.eps)
        s = torch.clamp(dL / norm_sq, -self.s_clip, self.s_clip)
        daw = ((da * s.view(K, B, 1, 1, 1)) / B).sum(dim=0)                  # (B,C,H,W)
        dW = F.conv2d(h_in.transpose(0, 1), daw.transpose(0, 1),
                      padding=net.pad).transpose(0, 1)
        db = daw.sum(dim=[0, 2, 3])
        net.W[l].sub_(self.lr_bb * (dW / K + self.wd_bb * net.W[l]))
        net.b[l].sub_(self.lr_bb * db / K)

    @torch.no_grad()
    def _update_linear(self, net, l, h_in, y):
        B = h_in.size(0)
        K, sigma = self.K, self.sigma_bb
        a_clean = h_in @ net.W[l].t() + net.b[l]                            # pre-activation
        eps = torch.randn(K, B, a_clean.size(1), device=self.device) * sigma
        a_exp = a_clean.unsqueeze(0)
        h_plus = F.relu(a_exp + eps).view(K * B, -1)
        h_minus = F.relu(a_exp - eps).view(K * B, -1)
        y_exp = y.repeat(K)
        dL = (_ce_none(net.critic_logits(l, h_plus, ema=True), y_exp)
              - _ce_none(net.critic_logits(l, h_minus, ema=True), y_exp)).view(K, B)
        da = 2.0 * eps
        norm_sq = da.pow(2).mean(dim=2).clamp(min=self.eps)                 # (K,B)
        s = torch.clamp(dL / norm_sq, -self.s_clip, self.s_clip)
        g = (da * s.unsqueeze(-1)) / B                                      # (K,B,out)
        dW = torch.einsum("kbo,bi->oi", g, h_in) / K
        db = g.sum(dim=[0, 1]) / K
        net.W[l].sub_(self.lr_bb * (dW + self.wd_bb * net.W[l]))
        net.b[l].sub_(self.lr_bb * db)

    # ---- critic l (perturb logits directly) ----
    @torch.no_grad()
    def update_critic(self, net, l, h_l, y):
        B = h_l.size(0)
        feat = net.pool_cls(h_l, l)
        logits = feat @ net.U[l].t() + net.c[l]
        dU = torch.zeros_like(net.U[l]); dc = torch.zeros_like(net.c[l])
        for _ in range(self.K):
            eps = torch.randn_like(logits) * self.sigma_cls
            dL = _ce_none(logits + eps, y) - _ce_none(logits - eps, y)
            den = 2.0 * (eps.pow(2).sum(1) + self.eps)
            s = torch.clamp(dL / den, -self.s_clip, self.s_clip)
            dU.add_((eps.t() @ (s.unsqueeze(1) * feat)) / B)
            dc.add_((s.unsqueeze(1) * eps).mean(0))
        net.U[l].sub_(self.lr_cls * dU / self.K)
        net.c[l].sub_(self.lr_cls * dc / self.K)
        net.sync_ema(l, self.ema_beta)

    # ---- FC projection (CNN only): perturb head logits, project back ----
    @torch.no_grad()
    def update_fc(self, net, h_last, y):
        if not net.has_fc:
            return
        B = h_last.size(0)
        hp = net.backbone_feat(h_last)
        h_fc = F.relu(hp @ net.W_fc.t() + net.b_fc)
        logits = h_fc @ net.W_head.t() + net.b_head
        dW = torch.zeros_like(net.W_fc); db = torch.zeros_like(net.b_fc)
        for _ in range(self.K):
            eps = torch.randn(B, net.C, device=self.device) * self.sigma_fc
            dL = _ce_none(logits + eps, y) - _ce_none(logits - eps, y)
            den = 2.0 * (eps.pow(2).sum(1) + self.eps)
            s = torch.clamp(dL / den, -self.s_clip, self.s_clip)
            eps_fc = eps @ net.W_head                                      # back-project to FC space
            dW.add_((eps_fc.t() @ (s.unsqueeze(1) * hp)) / B)
            db.add_((s.unsqueeze(1) * eps_fc).mean(0))
        net.W_fc.sub_(self.lr_fc * (dW / self.K + self.wd_fc * net.W_fc))
        net.b_fc.sub_(self.lr_fc * db / self.K)

    # ---- head ----
    @torch.no_grad()
    def update_head(self, net, h_last, y):
        B = h_last.size(0)
        feat = net.head_feat(h_last)
        logits = feat @ net.W_head.t() + net.b_head
        dW = torch.zeros_like(net.W_head); db = torch.zeros_like(net.b_head)
        for _ in range(self.K):
            eps = torch.randn_like(logits) * self.sigma_head
            dL = _ce_none(logits + eps, y) - _ce_none(logits - eps, y)
            den = 2.0 * (eps.pow(2).sum(1) + self.eps)
            s = torch.clamp(dL / den, -self.s_clip, self.s_clip)
            dW.add_((eps.t() @ (s.unsqueeze(1) * feat)) / B)
            db.add_((s.unsqueeze(1) * eps).mean(0))
        net.W_head.sub_(self.lr_head * (dW / self.K + self.wd_head * net.W_head))
        net.b_head.sub_(self.lr_head * db / self.K)
        self._clip_head(net)

    def _clip_head(self, net):
        if self.head_max_norm > 0:
            norms = net.W_head.norm(dim=1, keepdim=True)
            net.W_head.mul_(torch.clamp(self.head_max_norm / (norms + 1e-12), max=1.0))


# =====================================================================
#  BLANP-Exact  --  exact single-layer gradient, stop-grad at boundary
# =====================================================================
class ExactEstimator:
    def __init__(self, cfg, device):
        self.device = device
        self.ema_beta = cfg.get("ema_beta", 0.99)
        o = cfg["optim"]
        self.lr_bb = o["lr_backbone"]
        self.lr_fc = o.get("lr_fc", o["lr_backbone"])
        self.lr_head = o["lr_head"]
        self.lr_cls = o["lr_cls"]
        self.wd_bb = o.get("wd_backbone", 0.0)
        self.wd_fc = o.get("wd_fc", 0.0)
        self.wd_head = o.get("wd_head", 0.0)
        self.head_max_norm = o.get("head_max_norm", 0.0)

    def decay_lr(self, factor):
        self.lr_bb *= factor
        self.lr_fc *= factor
        self.lr_head *= factor
        self.lr_cls *= factor

    # ---- backbone layer l: exact grad of the EMA-critic loss, sg on input ----
    def update_backbone(self, net, l, h_in, y):
        h_sg = h_in.detach()
        net.W[l].requires_grad_(True); net.b[l].requires_grad_(True)
        if net.arch == "cnn":
            a = F.conv2d(h_sg, net.W[l], net.b[l], padding=net.pad)
            mu = a.mean([0, 2, 3], keepdim=True)
            va = a.var([0, 2, 3], keepdim=True, unbiased=False)
            an = (a - mu) / (va + net.bn_eps).sqrt()
            if net.bn_gamma[l] is not None:
                an = net.bn_gamma[l].detach().view(1, -1, 1, 1) * an \
                     + net.bn_beta[l].detach().view(1, -1, 1, 1)
            h = F.relu(an)
            if net.pool_after[l]:
                h = F.max_pool2d(h, 2)
        else:
            h = F.relu(h_sg @ net.W[l].t() + net.b[l])
        logits = net.pool_cls(h, l) @ net.U_ema[l].detach().t() + net.c_ema[l].detach()
        F.cross_entropy(logits, y).backward()
        with torch.no_grad():
            net.W[l].sub_(self.lr_bb * (net.W[l].grad + self.wd_bb * net.W[l]))
            net.b[l].sub_(self.lr_bb * net.b[l].grad)
            net.W[l].grad = net.b[l].grad = None
        net.W[l].requires_grad_(False); net.b[l].requires_grad_(False)

    # ---- critic l: exact grad of its own loss, sg on features ----
    def update_critic(self, net, l, h_l, y):
        feat = net.pool_cls(h_l.detach(), l)
        net.U[l].requires_grad_(True); net.c[l].requires_grad_(True)
        F.cross_entropy(feat @ net.U[l].t() + net.c[l], y).backward()
        with torch.no_grad():
            net.U[l].sub_(self.lr_cls * net.U[l].grad)
            net.c[l].sub_(self.lr_cls * net.c[l].grad)
            net.U[l].grad = net.c[l].grad = None
        net.U[l].requires_grad_(False); net.c[l].requires_grad_(False)
        net.sync_ema(l, self.ema_beta)

    # ---- FC: grad from head loss, conv output + head weights detached ----
    def update_fc(self, net, h_last, y):
        if not net.has_fc:
            return
        hp = net.backbone_feat(h_last.detach())
        net.W_fc.requires_grad_(True); net.b_fc.requires_grad_(True)
        h_fc = F.relu(hp @ net.W_fc.t() + net.b_fc)
        logits = h_fc @ net.W_head.detach().t() + net.b_head.detach()
        F.cross_entropy(logits, y).backward()
        with torch.no_grad():
            net.W_fc.sub_(self.lr_fc * (net.W_fc.grad + self.wd_fc * net.W_fc))
            net.b_fc.sub_(self.lr_fc * net.b_fc.grad)
            net.W_fc.grad = net.b_fc.grad = None
        net.W_fc.requires_grad_(False); net.b_fc.requires_grad_(False)

    # ---- head: grad of its own logits, sg on the representation ----
    def update_head(self, net, h_last, y):
        feat = net.head_feat(h_last).detach()
        net.W_head.requires_grad_(True); net.b_head.requires_grad_(True)
        F.cross_entropy(feat @ net.W_head.t() + net.b_head, y).backward()
        with torch.no_grad():
            net.W_head.sub_(self.lr_head * (net.W_head.grad + self.wd_head * net.W_head))
            net.b_head.sub_(self.lr_head * net.b_head.grad)
            net.W_head.grad = net.b_head.grad = None
            if self.head_max_norm > 0:
                norms = net.W_head.norm(dim=1, keepdim=True)
                net.W_head.mul_(torch.clamp(self.head_max_norm / (norms + 1e-12), max=1.0))
        net.W_head.requires_grad_(False); net.b_head.requires_grad_(False)


def build_estimator(cfg, device):
    kind = cfg.get("estimator", "noise").lower()
    if kind in ("noise", "blanp"):
        return NoiseEstimator(cfg, device)
    if kind in ("exact", "blanp-exact"):
        return ExactEstimator(cfg, device)
    raise ValueError(f"unknown estimator: {kind}")
