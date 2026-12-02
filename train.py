"""In-memory detector and joint-model optimization."""

import math

import torch
from torch.nn import functional as F
from torch.optim import AdamW

from data_augmentation import PairedAugmentation
from models.localization import slice_presence_targets
from models.loss import MultiTaskLoss


def learning_rate(epoch: int, epochs: int = 150) -> float:
    """One-based epoch schedule with ten warm-up epochs and cosine decay."""
    if not 1 <= epoch <= epochs or epochs <= 10:
        raise ValueError("Use epochs > 10 and epoch in [1, epochs].")
    if epoch <= 10:
        return 1e-5 + (2e-5 - 1e-5) * (epoch - 1) / 9
    return 0.5 * 2e-5 * (1 + math.cos(math.pi * (epoch - 10) / (epochs - 10)))


def make_optimizer(model, criterion, freeze_stages: int = 2):
    """Freeze early Swin stages and optimize model parameters and task weights.

    freeze_stages selects the initial encoder stages, counting from the finest
    scale. Public pretrained backbone tensors can be loaded with load_state_dict.
    """
    if not 0 <= freeze_stages < 4:
        raise ValueError("Freeze zero to three early encoder stages.")
    if freeze_stages:
        model.encoder.patch_embed.requires_grad_(False)
        model.encoder.patch_normalization.requires_grad_(False)
    for stage in model.encoder.stages[:freeze_stages]:
        stage.requires_grad_(False)
    for merger in model.encoder.patch_mergers[:max(0, freeze_stages - 1)]:
        merger.requires_grad_(False)
    return AdamW(
        [
            {"params": [p for p in model.parameters() if p.requires_grad],
             "weight_decay": 1e-4},
            {"params": criterion.parameters(), "weight_decay": 0.0},
        ],
        lr=1e-5,
    )


def train_epoch(model, criterion, optimizer, batches, epoch,
                augmentation=None, epochs=150):
    """Optimize equation (16) on batches (V, y_seg, y_cls).

    V has shape [B, 1, 64, 64, 64], y_seg [B, 64, 64, 64], y_cls [B].
    The manuscript uses batch size two and three sampled augmentations.
    """
    model.train()
    criterion.train()
    device = next(model.parameters()).device
    if augmentation is None:
        augmentation = PairedAugmentation(k=3)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(epoch, epochs)
    for V, y_seg, y_cls in batches:
        V, y_seg = augmentation(V, y_seg)
        V = V.to(device=device, dtype=torch.float32)
        y_seg = y_seg.to(device=device, dtype=torch.long)
        y_cls = y_cls.to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(V)
        L_joint, _ = criterion(
            prediction["S"], prediction["z_met"], prediction["z_aux"],
            y_seg, y_cls, prediction["L_bal"],
        )
        L_joint.backward()
        optimizer.step()


def train(model, batches, *, epochs=150, freeze_stages=2):
    """Train on a re-iterable minibatch collection using the paper schedule."""
    criterion = MultiTaskLoss().to(next(model.parameters()).device)
    optimizer = make_optimizer(model, criterion, freeze_stages)
    augmentation = PairedAugmentation(k=3)
    for epoch in range(1, epochs + 1):
        train_epoch(model, criterion, optimizer, batches, epoch, augmentation, epochs)
    return model, criterion


def train_localizer_epoch(localizer, batches, optimizer):
    """Train the three ResNet-50 detectors from (volume, tumor_mask) pairs.

    Each volume and mask is [D, H, W]. Slice labels encode mask presence.
    """
    localizer.train()
    device = next(localizer.parameters()).device
    for volume, mask in batches:
        volume = volume.to(device=device, dtype=torch.float32)
        mask = mask.to(device=device)
        for axis, classifier in enumerate(localizer.classifiers):
            slices = volume.movedim(axis, 0).unsqueeze(1)
            labels = slice_presence_targets(mask, axis)
            for images, targets in zip(slices.split(localizer.slice_batch_size),
                                       labels.split(localizer.slice_batch_size)):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(classifier(images), targets)
                loss.backward()
                optimizer.step()
