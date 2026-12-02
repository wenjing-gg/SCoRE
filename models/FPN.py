"""WRT-FPN feature aggregation from Section III-C3 and Figure 3.

Each level combines the current and adjacent encoder scales through SAF.
The four pyramid outputs are aligned and summed, then a horizontal convolution
forms the spatial feature volume F. Global pooling produces FPN_logit.
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as functional


class ChannelAttention(nn.Module):
    """Shared channel projection of global average and maximum descriptors."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden_channels = max(1, channels // reduction)
        self.projection = nn.Sequential(
            nn.Linear(channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        average = x.mean(dim=(2, 3, 4))
        maximum = x.amax(dim=(2, 3, 4))
        weights = torch.sigmoid(self.projection(average) + self.projection(maximum))
        return weights[:, :, None, None, None]


class SpatialAttention(nn.Module):
    """Spatial convolution of channel-average and channel-maximum responses."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("Spatial attention uses an odd kernel size.")
        self.convolution = nn.Conv3d(2, 1, kernel_size, padding=kernel_size // 2)

    def forward(self, x: Tensor) -> Tensor:
        descriptors = torch.cat(
            (x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)), dim=1
        )
        return torch.sigmoid(self.convolution(descriptors))


class SCAM(nn.Module):
    """Sequential channel and spatial response recalibration."""

    def __init__(self, channels: int, reduction: int = 4, spatial_kernel: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x: Tensor) -> Tensor:
        x = x * self.channel_attention(x)
        return x * self.spatial_attention(x)


class SAF(nn.Module):
    """Align adjacent scales, sum their features, and apply SCAM refinement."""

    def __init__(self, channels: int, reduction: int = 4, spatial_kernel: int = 7):
        super().__init__()
        self.scam = SCAM(channels, reduction, spatial_kernel)
        self.refinement = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(channels),
            nn.ReLU(),
        )

    def forward(
        self,
        current: Tensor,
        lower_resolution: Tensor | None,
        higher_resolution: Tensor | None,
    ) -> Tensor:
        target_size = current.shape[2:]
        fused = current
        if lower_resolution is not None:
            fused = fused + functional.interpolate(
                lower_resolution, size=target_size,
                mode="trilinear", align_corners=False,
            )
        if higher_resolution is not None:
            fused = fused + functional.adaptive_avg_pool3d(higher_resolution, target_size)
        return self.refinement(self.scam(fused))


class WRTFPN(nn.Module):
    """Fuse four encoder levels with channel widths C, 2C, 4C, and 8C.

    Inputs are ordered fine to coarse. Each FPN_i preserves its encoder grid
    with fpn_channels channels. F is the horizontally refined aggregation on
    the finest grid and conditions the regional classifier alongside S.
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        fpn_channels: int = 48,
        reduction: int = 4,
        spatial_kernel: int = 7,
    ):
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError("WRT-FPN combines the four encoder scales.")
        self.fpn_channels = fpn_channels
        self.channel_alignment = nn.ModuleList(
            nn.Conv3d(channels, fpn_channels, 1) for channels in in_channels
        )
        self.saf_modules = nn.ModuleList(
            SAF(fpn_channels, reduction, spatial_kernel) for _ in in_channels
        )
        self.output_convolutions = nn.ModuleList(
            nn.Conv3d(fpn_channels, fpn_channels, 1) for _ in in_channels
        )
        self.horizontal_convolution = nn.Conv3d(
            fpn_channels, fpn_channels, 3, padding=1
        )

    def forward(self, features: Sequence[Tensor]) -> dict[str, Tensor | tuple[Tensor, ...]]:
        if len(features) != 4:
            raise ValueError("Supply the four encoder feature volumes in fine-to-coarse order.")
        aligned = [conv(f) for conv, f in zip(self.channel_alignment, features)]
        pyramid = []
        for i, (saf, projection) in enumerate(zip(self.saf_modules, self.output_convolutions)):
            lower_resolution = aligned[i + 1] if i < 3 else None
            higher_resolution = aligned[i - 1] if i > 0 else None
            pyramid.append(projection(saf(aligned[i], lower_resolution, higher_resolution)))
        FPN_i = tuple(pyramid)

        target_size = FPN_i[0].shape[2:]
        aggregated = FPN_i[0]
        for feature in FPN_i[1:]:
            aggregated = aggregated + functional.interpolate(
                feature, size=target_size, mode="trilinear", align_corners=False
            )
        F = self.horizontal_convolution(aggregated)
        FPN_logit = F.mean(dim=(2, 3, 4))
        return {"F": F, "FPN_i": FPN_i, "FPN_logit": FPN_logit}
