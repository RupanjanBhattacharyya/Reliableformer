"""
cifar/dataset.py
================
CIFAR-10 data loader that matches the mnist/dataset.py interface used by
train_transformer.py, so the ViT pipeline can swap MNIST → CIFAR-10 with a
single import change.

CIFAR-10 images are already 32×32 RGB, so (unlike MNIST) no padding is
needed: the 8×8 patch grid tiles the image exactly (4×4 = 16 patches,
matching the NetWork_Transformer.csv IFM 32×32×3 / kernel 8×8 entry).

Also re-exports get10 (the original DNN+NeuroSim VGG-8 CIFAR-10 loader in
models/dataset.py) so the legacy `from cifar import dataset` imports in
train.py / inference.py keep working.
"""

import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Legacy re-export: original VGG-8 loader (train.py / inference.py).
from models.dataset import get10  # noqa: F401


def get_cifar10(batch_size: int = 200,
                num_workers: int = 1,
                data_root: str = '/tmp/public_dataset/pytorch',
                strong_aug: bool = True):
    """
    Returns (train_loader, test_loader) for CIFAR-10 for the ViT pipeline.

    Preprocessing:
      Train (strong_aug=True): RandomCrop(pad 4) + HorizontalFlip + RandAugment
             + [-1,1] normalise + RandomErasing(0.25).  This is the standard
             from-scratch ViT-on-CIFAR augmentation recipe; combined with
             mixup/cutmix (applied in the training loop, which needs the labels)
             and label smoothing, it is what lifts a from-scratch ViT past ~80%.
      Train (strong_aug=False): crop + flip only (legacy / FP-sanity runs).
      Test : normalise to [-1, +1] only.

    Images stay 32×32×3 — the ViT patch embedding tiles them into a grid of
    RGB patches (patch 4 → 8×8 grid = 64 tokens, patch_dim = 3·4·4 = 48).
    """
    os.makedirs(data_root, exist_ok=True)

    norm = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

    if strong_aug:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            norm,                                    # [0,1] → [-1,1]
            transforms.RandomErasing(p=0.25),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            norm,
        ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        norm,
    ])

    train_set = datasets.CIFAR10(
        root=data_root, train=True,  download=True, transform=train_transform)
    test_set  = datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=test_transform)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(
        test_set,  batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True)

    return train_loader, test_loader
