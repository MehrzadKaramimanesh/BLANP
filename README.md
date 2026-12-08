# BLANP: Memory-Efficient Backpropagation-Free Local Training via Antithetic Node Perturbation

Official implementation of **BLANP**, a forward-only, strictly layer-local
training algorithm. Each layer learns from its own activations with no backward
pass and no cross-layer gradient, so activation memory is bounded by a single
layer instead of growing with network depth.

- **Paper (OpenReview):** https://openreview.net/forum?id=446EXQoY2A
- **NeurIPS 2026**

Two estimators are provided behind one interface:

| Estimator | How a layer updates | When to use |
|-----------|---------------------|-------------|
| **BLANP** (`noise`) | Zeroth-order antithetic node perturbation — two forward passes (`+η`, `−η`), no derivative anywhere | Most memory-constrained / neuromorphic / edge hardware |
| **BLANP-Exact** (`exact`) | Exact single-layer gradient via autograd on a detached input (stop-gradient at the layer boundary) | When a bit more compute buys accuracy closer to BP |

Both keep the same `O(1)`-in-depth memory footprint, a frozen EMA critic per
layer as a stationary target, and (for the noise variant) affine-free
BatchNorm so the layer cannot rescale away the injected noise.

## Install

```bash
pip install -r requirements.txt
```

Requires Python 3.9+ and PyTorch 2.0+. A CUDA GPU is recommended but not required.

## Quick start

Training is driven entirely by a YAML config — the architecture, estimator,
dataset, and every hyperparameter live there, so you never edit the code:

```bash
# BLANP (noise) on CIFAR-10, 3-block CNN + FC
python train.py --config configs/cifar10_cnn_noise.yaml

# BLANP-Exact on CIFAR-10
python train.py --config configs/cifar10_cnn_exact.yaml

# BLANP (noise) on an MLP (Fashion-MNIST by default)
python train.py --config configs/mnist_mlp_noise.yaml
```

Any field can be overridden on the command line (dotted keys reach nested
sections):

```bash
python train.py --config configs/cifar10_cnn_noise.yaml \
    --num_epochs 100 --batch_size 256 --optim.lr_head 0.05 --dataset mnist
```

## Configure your own run

Everything is set in the config; the most useful knobs:

```yaml
arch: cnn               # "cnn" or "mlp"
estimator: noise        # "noise" (BLANP) or "exact" (BLANP-Exact)
dataset: cifar10        # cifar10 | mnist | fashion_mnist

# CNN backbone (depth = len(conv_channels))
conv_channels: [64, 64, 128]
pool_after:   [true, true, true]
cls_pool_p:    4         # adaptive-pool size feeding each critic / FC
fc_dim:        1024      # 0 disables the FC projection
affine_bn:     false     # false = affine-free BN (BLANP default)

# MLP backbone instead:
# arch: mlp
# hidden_sizes: [512, 512, 512]

K: 16                    # antithetic perturbations per update (noise only)
ema_beta: 0.99           # frozen-critic EMA
noise: { sigma_backbone: 0.02, sigma_cls: 0.02, sigma_head: 0.10 }
optim: { lr_backbone: 0.05, lr_head: 0.025, lr_cls: 0.025, head_max_norm: 10.0 }
lr_decay_epochs: [200, 300, 400]
```

- **Architecture / depth:** set `conv_channels` (CNN) or `hidden_sizes` (MLP) to
  any widths and depth — one critic is attached to every layer automatically.
- **Dataset:** `cifar10`, `mnist`, or `fashion_mnist`; input channels and size
  are inferred, so the same config works across datasets.

## Repository layout

```
blanp/
  model.py        generic MLP / CNN backbone with per-layer critics + head
  estimators.py   NoiseEstimator (BLANP) and ExactEstimator (BLANP-Exact)
  data.py         CIFAR-10 / MNIST / Fashion-MNIST loaders
  engine.py       training loop + evaluation (head and per-layer critics)
train.py          entry point: reads a config, builds everything, trains
configs/          ready-to-run configs reproducing the paper's main rows
```

## Citation

```bibtex
@inproceedings{karamimanesh2026blanp,
  title     = {{BLANP}: Memory-Efficient Backpropagation-Free Local Training via Antithetic Node Perturbation},
  author    = {Karamimanesh, Mehrzad and van Gerven, Marcel and Shahsavari, Mahyar},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
