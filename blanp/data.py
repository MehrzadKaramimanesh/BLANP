"""Dataset loaders. CIFAR-10 is the default; MNIST and Fashion-MNIST are
available with the same interface by setting `dataset` in the config."""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "mnist": ((0.1307,), (0.3081,)),
    "fashion_mnist": ((0.2860,), (0.3530,)),
}
_META = {  # (torchvision class, in_channels, input_hw)
    "cifar10": (datasets.CIFAR10, 3, 32),
    "mnist": (datasets.MNIST, 1, 28),
    "fashion_mnist": (datasets.FashionMNIST, 1, 28),
}


def dataset_meta(name):
    """Return (in_channels, input_hw, in_dim) for the chosen dataset."""
    _, ch, hw = _META[name]
    return ch, hw, ch * hw * hw


def build_loaders(cfg):
    name = cfg.get("dataset", "cifar10")
    cls, ch, hw = _META[name]
    mean, std = _STATS[name]
    root = cfg.get("data_root", "./data")
    bs = cfg.get("batch_size", 128)
    workers = cfg.get("num_workers", 4)
    augment = cfg.get("augment", name == "cifar10")

    train_tf = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    if augment:
        train_tf = [transforms.RandomCrop(hw, padding=4),
                    transforms.RandomHorizontalFlip()] + train_tf
    test_tf = [transforms.ToTensor(), transforms.Normalize(mean, std)]

    train_set = cls(root, train=True, download=True, transform=transforms.Compose(train_tf))
    test_set = cls(root, train=False, download=True, transform=transforms.Compose(test_tf))

    train_loader = DataLoader(train_set, batch_size=bs, shuffle=True, drop_last=True,
                              pin_memory=True, num_workers=workers,
                              persistent_workers=workers > 0)
    test_loader = DataLoader(test_set, batch_size=bs, shuffle=False,
                             pin_memory=True, num_workers=workers,
                             persistent_workers=workers > 0)
    return train_loader, test_loader
