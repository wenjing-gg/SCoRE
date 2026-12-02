"""Tri-planar ResNet-50 localization and geometric VOI construction (III-B)."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import resnet50


class SliceClassifier(nn.Module):
    """Classify normalized CT slices by tumor-mask presence with ResNet-50."""

    def __init__(self, image_size: int = 224):
        super().__init__()
        self.image_size = image_size
        self.resnet = resnet50(weights=None)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 2)

    def forward(self, slices: Tensor) -> Tensor:
        slices = F.interpolate(slices, size=(self.image_size, self.image_size),
                               mode="bilinear", align_corners=False)
        return self.resnet(slices.expand(-1, 3, -1, -1))


def slice_presence_targets(mask: Tensor, axis: int) -> Tensor:
    """Binary labels for slices on one axis of a [D, H, W] tumor mask."""
    return mask.movedim(axis, 0).flatten(1).bool().any(dim=1).long()


def resize_voi(crop: Tensor, spacing: Sequence[float], *, is_mask=False) -> Tensor:
    """Isotropic resampling, longest-edge resize to 64, and symmetric zero pad.

    spacing follows [D, H, W]. The finest input spacing sets the isotropic
    grid. Image interpolation is trilinear and mask interpolation is nearest.
    """
    if len(spacing) != 3 or min(spacing) <= 0:
        raise ValueError("Provide three positive voxel spacings in D, H, W order.")
    iso_spacing = min(spacing)
    iso_shape = tuple(max(1, round(n * step / iso_spacing))
                      for n, step in zip(crop.shape, spacing))
    longest = max(iso_shape)
    output_shape = tuple(max(1, round(64 * n / longest)) for n in iso_shape)
    mode = "nearest" if is_mask else "trilinear"
    options = {} if is_mask else {"align_corners": False}
    volume = crop.float()[None, None]
    volume = F.interpolate(volume, size=iso_shape, mode=mode, **options)
    volume = F.interpolate(volume, size=output_shape, mode=mode, **options)
    padding = []
    for n in reversed(output_shape):
        before = (64 - n) // 2
        padding.extend((before, 64 - n - before))
    return F.pad(volume, padding)[0]  # [1, 64, 64, 64].


class TriPlanarVOI(nn.Module):
    """Fuse axial, coronal and sagittal detections into a tumor-centered VOI.

    Each plane uses its own ResNet-50. A positive-class probability of at
    least positive_threshold includes the slice in that plane's extent.
    Extents are expanded by 20% on each side and clipped to the image domain.
    Detector weights are trained using slice_presence_targets.
    """

    def __init__(self, positive_threshold: float = 0.5,
                 detector_image_size: int = 224, slice_batch_size: int = 16):
        super().__init__()
        self.classifiers = nn.ModuleList(
            SliceClassifier(detector_image_size) for _ in range(3)
        )
        self.positive_threshold = positive_threshold
        self.slice_batch_size = slice_batch_size

    @torch.no_grad()
    def locate(self, volume: Tensor) -> tuple[slice, slice, slice]:
        """Input is a normalized [D, H, W] volume, with detectors in eval mode."""
        bounds = []
        for axis, classifier in enumerate(self.classifiers):
            if classifier.training:
                raise ValueError("Set localization detectors to eval mode before cropping.")
            slices = volume.movedim(axis, 0).unsqueeze(1)
            logits = torch.cat([classifier(batch)
                                for batch in slices.split(self.slice_batch_size)])
            indices = (logits.softmax(-1)[:, 1] >= self.positive_threshold).nonzero(as_tuple=True)[0]
            if indices.numel() == 0:
                raise ValueError("No positive slice detected on a localization plane.")
            start, stop = int(indices[0]), int(indices[-1]) + 1
            margin = 0.2 * (stop - start)
            bounds.append(slice(max(0, math.floor(start - margin)),
                                min(volume.shape[axis], math.ceil(stop + margin))))
        return tuple(bounds)

    def forward(self, volume: Tensor, spacing: Sequence[float], mask: Tensor | None = None):
        """Return V, or (V, transformed_mask) when a training mask is provided."""
        bounds = self.locate(volume)
        V = resize_voi(volume[bounds], spacing)
        if mask is None:
            return V
        y_seg = resize_voi(mask[bounds], spacing, is_mask=True)[0].long()
        return V, y_seg


class SCoREPipeline(nn.Module):
    """Single-volume inference from tri-planar localization to both outputs."""

    def __init__(self, feature_size: int = 48):
        super().__init__()
        from .score import SCoRE
        self.localizer = TriPlanarVOI()
        self.score = SCoRE(feature_size=feature_size)

    def forward(self, volume: Tensor, spacing: Sequence[float]):
        V = self.localizer(volume, spacing)
        return self.score(V.unsqueeze(0))
