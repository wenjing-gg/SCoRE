"""In-memory detector and joint-model optimization."""

import math

import torch
from torch.nn import functional as F
from torch.optim import AdamW

from data_augmentation import PairedAugmentation
from models.localization import slice_presence_targets
from models.loss import MultiTaskLoss


def initialize_swinunetr_backbone(encoder, pretrained_weights):
    """Initialize the four stages from public MONAI SwinUNETR parameters.

    Accept a loaded checkpoint containing ``state_dict`` or the state dictionary
    itself. The public pretraining checkpoint uses ``module.`` prefixes; MONAI
    network checkpoints use ``swinViT.``. Every parameter in this encoder is
    transferred. The source decoder and its final 1/32-scale downsample are not
    part of the four-scale encoder described in Section III-C2.
    """
    source = pretrained_weights.get("state_dict", pretrained_weights)
    source = {key.removeprefix("module.").removeprefix("swinViT."): value
              for key, value in source.items()}
    mapped = {}
    for parameter in ("weight", "bias"):
        mapped[f"patch_embed.{parameter}"] = source[f"patch_embed.proj.{parameter}"]

    for stage_index, stage in enumerate(encoder.stages):
        for pair_index, _ in enumerate(stage):
            target = f"stages.{stage_index}.{pair_index}."
            for sublayer, (attention, suffix) in enumerate((("W_MSA", "w"),
                                                           ("SW_MSA", "sw"))):
                block_index = 2 * pair_index + sublayer
                origin = f"layers{stage_index + 1}.0.blocks.{block_index}."
                mapped[target + attention + ".relative_position_bias_table"] = (
                    source[origin + "attn.relative_position_bias_table"]
                )
                for parameter in ("weight", "bias"):
                    for projection, value in zip(
                        ("W_Q", "W_K", "W_V"),
                        source[origin + f"attn.qkv.{parameter}"].chunk(3, dim=0),
                    ):
                        mapped[target + f"{attention}.{projection}.{parameter}"] = value
                    mapped[target + f"{attention}.W_O.{parameter}"] = (
                        source[origin + f"attn.proj.{parameter}"]
                    )
                    mapped[target + f"LN_{suffix}.{parameter}"] = source[
                        origin + f"norm1.{parameter}"
                    ]
                    mapped[target + f"LN_mlp_{suffix}.{parameter}"] = source[
                        origin + f"norm2.{parameter}"
                    ]
                    for layer, sequential_index in ((1, 0), (2, 3)):
                        key = origin + f"mlp.fc{layer}.{parameter}"
                        if key not in source:
                            key = origin + f"mlp.linear{layer}.{parameter}"
                        mapped[target + f"MLP_{suffix}.{sequential_index}.{parameter}"] = source[key]

    for index, _ in enumerate(encoder.patch_mergers):
        origin = f"layers{index + 1}.0.downsample."
        mapped[f"patch_mergers.{index}.projection.weight"] = source[origin + "reduction.weight"]
        for parameter in ("weight", "bias"):
            mapped[f"patch_mergers.{index}.normalization.{parameter}"] = source[
                origin + f"norm.{parameter}"
            ]
    encoder.load_state_dict(mapped, strict=True)


def learning_rate(epoch: int, epochs: int = 150) -> float:
    """One-based epoch schedule with ten warm-up epochs and cosine decay."""
    if not 1 <= epoch <= epochs or epochs <= 10:
        raise ValueError("Use epochs > 10 and epoch in [1, epochs].")
    if epoch <= 10:
        return 1e-5 + (2e-5 - 1e-5) * (epoch - 1) / 9
    return 0.5 * 2e-5 * (1 + math.cos(math.pi * (epoch - 10) / (epochs - 10)))


def make_optimizer(model, criterion, pretrained_weights, freeze_stages: int = 2):
    """Initialize the backbone, freeze early stages, and build AdamW.

    freeze_stages selects the initial encoder stages, counting from the finest
    scale. The paper specifies early-stage freezing; two is this implementation's
    default. Auxiliary heads and deeper encoder stages remain trainable.
    """
    if not 0 <= freeze_stages < 4:
        raise ValueError("Freeze zero to three early encoder stages.")
    initialize_swinunetr_backbone(model.encoder, pretrained_weights)
    if freeze_stages:
        model.encoder.patch_embed.requires_grad_(False)
        model.encoder.patch_normalization.requires_grad_(False)
    for stage in model.encoder.stages[:freeze_stages]:
        stage.requires_grad_(False)
    for merger in model.encoder.patch_mergers[:max(0, freeze_stages - 1)]:
        merger.requires_grad_(False)
    return AdamW(
        [p for p in model.parameters() if p.requires_grad] + list(criterion.parameters()),
        lr=1e-5,
        weight_decay=1e-4,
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


def train(model, batches, *, pretrained_weights, epochs=150, freeze_stages=2):
    """Initialize from public weights, then train with the paper schedule.

    batches is a re-iterable collection with batch size two. pretrained_weights
    is the loaded public SwinUNETR checkpoint passed to the backbone initializer.
    """
    criterion = MultiTaskLoss().to(next(model.parameters()).device)
    optimizer = make_optimizer(model, criterion, pretrained_weights, freeze_stages)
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
