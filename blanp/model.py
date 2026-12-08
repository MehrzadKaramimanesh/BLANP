"""
Generic BLANP network: a forward-only backbone with one local classifier
(critic) attached to every layer, plus an optional FC projection and an
output head.

The same class builds both an MLP and a CNN backbone from a config, so the
architecture, widths and depth are all set by the user without touching the
code. Parameters are kept as plain tensors (not nn.Module) because BLANP
updates them manually, layer by layer, with no global autograd graph.
"""

import math
import torch
import torch.nn.functional as F


def _he(shape, fan_in, device):
    return torch.randn(*shape, device=device) * math.sqrt(2.0 / fan_in)


class BLANPNet:
    """
    A layer-local network with per-layer critics.

    cfg fields used here
    --------------------
    arch            : "mlp" or "cnn"
    num_classes     : int
    affine_bn       : bool   (CNN only; False = affine-free BN, the BLANP default)
    bn_momentum, bn_eps

    MLP:
        in_dim          : flattened input size (e.g. 784)
        hidden_sizes    : list[int]
    CNN:
        in_channels     : int (e.g. 3)
        conv_channels   : list[int]  e.g. [64, 128, 256]
        conv_kernel, conv_padding
        pool_after      : list[bool]
        cls_pool_p      : int   (adaptive-avg-pool size feeding each critic / FC)
        fc_dim          : int   (0 disables the FC projection; CNN only)
        input_hw        : int   (spatial size of the input, e.g. 32)
    """

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        self.arch = cfg["arch"]
        self.C = cfg["num_classes"]
        self.bn_eps = cfg.get("bn_eps", 1e-5)
        self.bn_momentum = cfg.get("bn_momentum", 0.1)

        if self.arch == "mlp":
            self._build_mlp(cfg)
        elif self.arch == "cnn":
            self._build_cnn(cfg)
        else:
            raise ValueError(f"unknown arch: {self.arch}")

    # ---------------------------------------------------------------- build
    def _build_mlp(self, cfg):
        self.in_dim = cfg["in_dim"]
        sizes = [self.in_dim] + list(cfg["hidden_sizes"])
        self.num_layers = len(cfg["hidden_sizes"])
        self.W, self.b = [], []
        for i in range(self.num_layers):
            self.W.append(_he((sizes[i + 1], sizes[i]), sizes[i], self.device))
            self.b.append(torch.zeros(sizes[i + 1], device=self.device))
        self.has_fc = False
        self.feat_dim = sizes[-1]                 # head input
        self._cls_dim = [cfg["hidden_sizes"][l] for l in range(self.num_layers)]
        self._init_critics_and_head()

    def _build_cnn(self, cfg):
        self.in_channels = cfg["in_channels"]
        self.conv_channels = list(cfg["conv_channels"])
        self.channels = [self.in_channels] + self.conv_channels
        self.num_layers = len(self.conv_channels)
        self.k = cfg.get("conv_kernel", 3)
        self.pad = cfg.get("conv_padding", 1)
        self.pool_after = cfg.get("pool_after", [True] * self.num_layers)
        self.cls_pool_p = cfg.get("cls_pool_p", 4)
        self.affine_bn = cfg.get("affine_bn", False)   # BLANP default: affine-free

        self.W, self.b = [], []
        for i in range(self.num_layers):
            c_in, c_out = self.channels[i], self.channels[i + 1]
            fan_in = c_in * self.k * self.k
            self.W.append(_he((c_out, c_in, self.k, self.k), fan_in, self.device))
            self.b.append(torch.zeros(c_out, device=self.device))

        self.bn_mean = [torch.zeros(c, device=self.device) for c in self.conv_channels]
        self.bn_var = [torch.ones(c, device=self.device) for c in self.conv_channels]
        if self.affine_bn:
            self.bn_gamma = [torch.ones(c, device=self.device) for c in self.conv_channels]
            self.bn_beta = [torch.zeros(c, device=self.device) for c in self.conv_channels]
        else:
            self.bn_gamma = [None] * self.num_layers
            self.bn_beta = [None] * self.num_layers

        # each critic sees an adaptive-pooled feature map of its own channels
        p = self.cls_pool_p
        self._cls_dim = [self.conv_channels[l] * p * p for l in range(self.num_layers)]

        # optional FC projection before the head
        self.fc_dim = cfg.get("fc_dim", 0)
        self.has_fc = self.fc_dim > 0
        if self.has_fc:
            conv_out_dim = self.conv_channels[-1] * p * p
            self.W_fc = _he((self.fc_dim, conv_out_dim), conv_out_dim, self.device)
            self.b_fc = torch.zeros(self.fc_dim, device=self.device)
            self.feat_dim = self.fc_dim
        else:
            self.feat_dim = self.conv_channels[-1] * p * p

        self._init_critics_and_head()

    def _init_critics_and_head(self):
        self.U = [_he((self.C, d), d, self.device) for d in self._cls_dim]
        self.c = [torch.zeros(self.C, device=self.device) for _ in range(self.num_layers)]
        self.U_ema = [u.clone() for u in self.U]
        self.c_ema = [c.clone() for c in self.c]
        self.W_head = _he((self.C, self.feat_dim), self.feat_dim, self.device)
        self.b_head = torch.zeros(self.C, device=self.device)

    # ------------------------------------------------------------- forward
    def _bn(self, x, l, training):
        return F.batch_norm(
            x, self.bn_mean[l], self.bn_var[l],
            weight=self.bn_gamma[l], bias=self.bn_beta[l],
            training=training, momentum=self.bn_momentum, eps=self.bn_eps,
        )

    @torch.no_grad()
    def forward(self, x, training=True):
        """Return the list of activations [input, h1, ..., hL]."""
        if self.arch == "mlp":
            h = x.flatten(1)
            acts = [h]
            for l in range(self.num_layers):
                h = F.relu(h @ self.W[l].t() + self.b[l])
                acts.append(h)
            return acts
        # cnn
        h = x
        acts = [h]
        for l in range(self.num_layers):
            a = F.conv2d(h, self.W[l], self.b[l], padding=self.pad)
            a = self._bn(a, l, training)
            h = F.relu(a)
            if self.pool_after[l]:
                h = F.max_pool2d(h, 2)
            acts.append(h)
        return acts

    # ---------------- feature helpers (shared by estimators + eval) -------
    def pool_cls(self, h, l):
        """Feature vector fed to critic l."""
        if self.arch == "mlp":
            return h
        p = self.cls_pool_p
        return F.adaptive_avg_pool2d(h, (p, p)).flatten(1)

    def backbone_feat(self, h_last):
        """Feature map/vector feeding the FC+head path (before FC)."""
        if self.arch == "mlp":
            return h_last
        p = self.cls_pool_p
        return F.adaptive_avg_pool2d(h_last, (p, p)).flatten(1)

    @torch.no_grad()
    def head_feat(self, h_last):
        """Final representation fed to the head (after optional FC)."""
        feat = self.backbone_feat(h_last)
        if self.has_fc:
            feat = F.relu(feat @ self.W_fc.t() + self.b_fc)
        return feat

    def critic_logits(self, l, h, ema=False):
        U = self.U_ema[l] if ema else self.U[l]
        c = self.c_ema[l] if ema else self.c[l]
        return self.pool_cls(h, l) @ U.t() + c

    @torch.no_grad()
    def head_logits(self, h_last):
        return self.head_feat(h_last) @ self.W_head.t() + self.b_head

    @torch.no_grad()
    def sync_ema(self, l, beta):
        self.U_ema[l].mul_(beta).add_((1 - beta) * self.U[l])
        self.c_ema[l].mul_(beta).add_((1 - beta) * self.c[l])

    # ------------------------------------------------------------- io
    def state_dict(self):
        d = {
            "arch": self.arch, "W": self.W, "b": self.b,
            "U": self.U, "c": self.c, "U_ema": self.U_ema, "c_ema": self.c_ema,
            "W_head": self.W_head, "b_head": self.b_head,
        }
        if self.arch == "cnn":
            d.update({"bn_mean": self.bn_mean, "bn_var": self.bn_var,
                      "bn_gamma": self.bn_gamma, "bn_beta": self.bn_beta})
            if self.has_fc:
                d.update({"W_fc": self.W_fc, "b_fc": self.b_fc})
        return d
