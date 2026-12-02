"""Paired volume/mask augmentation from manuscript Section IV-B."""

import random
from collections.abc import Sequence

import torch
from monai.transforms import (
    EnsureTyped,
    RandAdjustContrastd,
    RandAffined,
    RandBiasFieldd,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandGibbsNoised,
    RandKSpaceSpikeNoised,
    RandRotated,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandZoomd,
)
from torch import Tensor


class PairedAugmentation:
    """Sample k = 3 transforms per volume from pools of sizes 6, 5 and 3.

    ``V`` has shape [B, 1, D, H, W], and ``y_seg`` has shape [B, D, H, W].
    Every selected spatial transform shares its random parameters between
    the volume and mask. Masks use nearest-neighbor interpolation. Intensity
    and artifact transforms operate on image voxels.
    """

    def __init__(
        self,
        k: int = 3,
        spatial_size: Sequence[int] = (64, 64, 64),
        seed: int | None = None,
    ) -> None:
        self.k = k
        self.random = random.Random(seed)
        keys = ("image", "mask")

        self.geometry = (
            RandFlipd(keys, spatial_axis=0, prob=1.0),
            RandFlipd(keys, spatial_axis=1, prob=1.0),
            RandFlipd(keys, spatial_axis=2, prob=1.0),
            RandZoomd(
                keys,
                min_zoom=0.8,
                max_zoom=1.2,
                mode=("trilinear", "nearest"),
                padding_mode="constant",
                keep_size=True,
                prob=1.0,
            ),
            RandRotated(
                keys,
                range_x=0.2,
                range_y=0.2,
                range_z=0.2,
                mode=("bilinear", "nearest"),
                padding_mode="zeros",
                keep_size=True,
                prob=1.0,
            ),
            RandAffined(
                keys,
                spatial_size=tuple(spatial_size),
                translate_range=tuple(0.1 * size for size in spatial_size),
                mode=("bilinear", "nearest"),
                padding_mode="zeros",
                prob=1.0,
            ),
        )
        self.intensity = (
            RandGaussianNoised("image", mean=0.0, std=0.05, prob=1.0),
            RandGaussianSmoothd(
                "image",
                sigma_x=(0.1, 1.5),
                sigma_y=(0.1, 1.5),
                sigma_z=(0.1, 1.5),
                prob=1.0,
            ),
            RandShiftIntensityd("image", offsets=0.1, prob=1.0),
            RandScaleIntensityd("image", factors=0.2, prob=1.0),
            RandAdjustContrastd("image", gamma=(0.7, 1.3), prob=1.0),
        )
        self.artifacts = (
            RandBiasFieldd("image", degree=3, coeff_range=(0.0, 0.2), prob=1.0),
            RandGibbsNoised("image", alpha=(0.0, 0.6), prob=1.0),
            RandKSpaceSpikeNoised("image", intensity_range=(0.9, 1.1), prob=1.0),
        )
        self.transforms = self.geometry + self.intensity + self.artifacts
        if not 0 <= k <= len(self.transforms):
            raise ValueError("k must be between 0 and the number of transforms.")
        if seed is not None:
            for transform in self.transforms:
                transform.set_random_state(seed=self.random.randrange(2**32))

    def __call__(self, V: Tensor, y_seg: Tensor) -> tuple[Tensor, Tensor]:
        if V.ndim != 5 or V.shape[1] != 1 or y_seg.shape != (V.shape[0], *V.shape[2:]):
            raise ValueError("Expected volumes [B, 1, D, H, W] and masks [B, D, H, W].")
        to_tensors = EnsureTyped(
            keys=("image", "mask"),
            dtype=(V.dtype, torch.long),
            device=V.device,
            track_meta=False,
        )
        images, masks = [], []
        for volume, mask in zip(V, y_seg):
            sample = {"image": volume, "mask": mask.unsqueeze(0)}
            for transform in self.random.sample(self.transforms, self.k):
                sample = transform(sample)
            sample = to_tensors(sample)
            images.append(sample["image"])
            masks.append(sample["mask"].squeeze(0))
        return torch.stack(images), torch.stack(masks)


__all__ = ["PairedAugmentation"]
