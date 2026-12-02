"""SCoRE's volumetric representation and directed task interaction."""

import torch
from torch import nn

from .attention import FourStageEncoder
from .FPN import WRTFPN
from .regional import KV_MoE


class InterSliceContextReweighting(nn.Module):
    """Mixed positional embedding, mixed pooling, and Eqs. (1)--(2).

    MP_hw concatenates the mean and maximum over H,W, producing q in R^(2D).
    A one-dimensional convolution fuses the two pooling channels and learns
    local depth relationships. Its sigmoid output gives one weight per slice.
    """

    def __init__(self, spatial_shape=(64, 64, 64), kernel_size=3):
        super().__init__()
        D, H, W = spatial_shape
        self.P_d = nn.Parameter(torch.zeros(1, 1, D, 1, 1))
        self.P_hw = nn.Parameter(torch.zeros(1, 1, 1, H, W))
        self.operator_1d = nn.Conv1d(2, 1, kernel_size,
                                     padding=kernel_size // 2, bias=False)

    def forward(self, V):
        V_prime = V + self.P_d + self.P_hw
        mean = V_prime.mean(dim=(3, 4)).squeeze(1)
        maximum = V_prime.amax(dim=(3, 4)).squeeze(1)
        q = torch.cat((mean, maximum), dim=-1)        # Eq. (1), [B, 2D]
        w = torch.sigmoid(self.operator_1d(q.reshape(V.shape[0], 2, V.shape[2])))
        U = V * w[:, :, :, None, None]               # Eq. (2), weights original V
        return U


class ECA(nn.Module):
    """Efficient channel attention over volumetric encoder features."""

    def __init__(self, kernel_size=3):
        super().__init__()
        self.channel_conv = nn.Conv1d(
            1, 1, kernel_size, padding=kernel_size // 2, bias=False
        )

    def forward(self, f):
        descriptor = f.mean(dim=(2, 3, 4)).unsqueeze(1)
        weights = self.channel_conv(descriptor).sigmoid().squeeze(1)
        return f * weights[:, :, None, None, None]


class DecoderResidualBlock(nn.Module):
    """Two 3 x 3 x 3 convolutions, instance normalization, and PReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.InstanceNorm3d(out_channels)
        self.activation1 = nn.PReLU()
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.InstanceNorm3d(out_channels)
        self.activation2 = nn.PReLU()
        self.residual = (nn.Identity() if in_channels == out_channels else
                         nn.Conv3d(in_channels, out_channels, 1))

    def forward(self, x):
        f = self.activation1(self.norm1(self.conv1(x)))
        f = self.norm2(self.conv2(f))
        return self.activation2(f + self.residual(x))


class SegmentationDecoder(nn.Module):
    """ECA residual skips, coarse-to-fine decoding, and two-channel logits S."""

    def __init__(self, feature_size=48, eca_kernel_size=3):
        super().__init__()
        channels = [feature_size * 2 ** i for i in range(4)]
        self.eca_modules = nn.ModuleList(ECA(eca_kernel_size) for _ in channels)
        self.bottleneck = DecoderResidualBlock(channels[-1], channels[-1])
        self.upsamplers = nn.ModuleList(
            nn.ConvTranspose3d(channels[i], channels[i - 1], 2, stride=2)
            for i in range(3, 0, -1)
        )
        self.residual_blocks = nn.ModuleList(
            DecoderResidualBlock(2 * channels[i], channels[i]) for i in range(2, -1, -1)
        )
        self.full_resolution_upsampler = nn.ConvTranspose3d(feature_size, feature_size, 2, stride=2)
        self.full_resolution_block = DecoderResidualBlock(feature_size, feature_size)
        self.seg_out = nn.Conv3d(feature_size, 2, 1)

    def forward(self, features):
        skips = [f + eca(f) for f, eca in zip(features, self.eca_modules)]
        decoder = self.bottleneck(skips[-1])
        for skip, upsample, block in zip(
                reversed(skips[:-1]), self.upsamplers, self.residual_blocks):
            decoder = block(torch.cat((skip, upsample(decoder)), dim=1))
        decoder = self.full_resolution_block(self.full_resolution_upsampler(decoder))
        return self.seg_out(decoder)


class AuxiliaryHead(nn.Module):
    """ECA, mixed global pooling, and an intermediate classification head."""

    def __init__(self, in_channels, num_classes=2, dropout=0.4, eca_kernel_size=3):
        super().__init__()
        self.eca = ECA(eca_kernel_size)
        self.pooling_fusion = nn.Linear(2 * in_channels, in_channels)
        hidden = max(1, 2 * in_channels // 3)
        self.classifier = nn.Sequential(nn.Linear(in_channels, hidden), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, f):
        f = self.eca(f)
        pooled = torch.cat((f.mean(dim=(2, 3, 4)), f.amax(dim=(2, 3, 4))), dim=1)
        return self.classifier(self.pooling_fusion(pooled))


class SCoRE(nn.Module):
    """Map a localized single-channel VOI V to S, z_met, and intermediate logits.

    The mask logits condition regional classification through Eqs. (4)--(10).
    Four auxiliary predictions z^(l) support the self-distillation objective.
    """

    def __init__(self, img_size=(64, 64, 64), feature_size=48,
                 depths=(2, 2, 2, 2), num_heads=(3, 6, 12, 24),
                 window_size=7, fpn_channels=48, dropout=0.0,
                 attention_dropout=0.0, auxiliary_dropout=0.4,
                 icr_kernel_size=3, eca_kernel_size=3):
        super().__init__()
        img_size = (img_size,) * 3 if isinstance(img_size, int) else tuple(img_size)
        if img_size != (64, 64, 64):
            raise ValueError("The VOI construction produces a 64 x 64 x 64 volume.")
        self.icr = InterSliceContextReweighting(img_size, icr_kernel_size)
        self.encoder = FourStageEncoder(feature_size=feature_size, depths=depths,
                                        num_heads=num_heads, window_size=window_size,
                                        dropout=dropout, attention_dropout=attention_dropout)
        self.decoder = SegmentationDecoder(feature_size, eca_kernel_size)
        channels = [feature_size * 2 ** i for i in range(4)]
        self.fpn = WRTFPN(channels, fpn_channels=fpn_channels)
        self.auxiliary_heads = nn.ModuleList(
            AuxiliaryHead(c, dropout=auxiliary_dropout, eca_kernel_size=eca_kernel_size)
            for c in channels
        )
        self.regional = KV_MoE(in_channels=fpn_channels, seg_channels=2)

    def forward(self, V):
        U = self.icr(V)
        features = self.encoder(U)
        S = self.decoder(features)
        pyramid = self.fpn(features)
        F = pyramid["F"]
        regional = self.regional(F, S)
        z_aux = tuple(head(f) for head, f in zip(self.auxiliary_heads, features))
        return {
            "S": S,
            "p_seg": torch.softmax(S, dim=1),
            "F": F,
            "FPN_i": pyramid["FPN_i"],
            "FPN_logit": pyramid["FPN_logit"],
            "z_aux": z_aux,
            **regional,
        }
