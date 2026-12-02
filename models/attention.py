"""Four-stage volumetric Transformer with the residual updates of Eq. (3)."""

from itertools import product

import torch
import torch.nn.functional as functional
from torch import nn


def _triple(value):
    return (value, value, value) if isinstance(value, int) else tuple(value)


def partition_windows(x, window):
    """[B, D, H, W, C] -> [B * number_of_windows, window_volume, C]."""
    B, D, H, W, C = x.shape
    wd, wh, ww = window
    return (x.reshape(B, D // wd, wd, H // wh, wh, W // ww, ww, C)
            .permute(0, 1, 3, 5, 2, 4, 6, 7)
            .reshape(-1, wd * wh * ww, C))


def reverse_windows(windows, window, shape):
    """Restore a padded volumetric tensor from its nonoverlapping windows."""
    B, D, H, W, C = shape
    wd, wh, ww = window
    return (windows.reshape(B, D // wd, H // wh, W // ww, wd, wh, ww, C)
            .permute(0, 1, 4, 2, 5, 3, 6, 7)
            .reshape(B, D, H, W, C))


class WindowAttention3D(nn.Module):
    """Window multi-head attention with optional periodic 3D shifting.

    Q=T W_Q, K=T W_K and V=T W_V are computed independently for each window.
    Shift masks prevent cyclic wraparound regions from attending to each other.
    Padded voxels are excluded from the keys available to valid queries.
    """

    def __init__(self, channels, num_heads, window_size=7, shifted=False,
                 attention_dropout=0.0, projection_dropout=0.0):
        super().__init__()
        if channels % num_heads:
            raise ValueError("The channel width must be divisible by the head count.")
        self.num_heads = num_heads
        self.window_size = _triple(window_size)
        self.shifted = shifted
        self.scale = (channels // num_heads) ** -0.5
        self.W_Q = nn.Linear(channels, channels)
        self.W_K = nn.Linear(channels, channels)
        self.W_V = nn.Linear(channels, channels)
        self.W_O = nn.Linear(channels, channels)
        wd, wh, ww = self.window_size
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * wd - 1) * (2 * wh - 1) * (2 * ww - 1), num_heads)
        )
        coordinates = torch.stack(torch.meshgrid(
            torch.arange(wd), torch.arange(wh), torch.arange(ww), indexing="ij"
        )).flatten(1)
        offsets = coordinates[:, :, None] - coordinates[:, None, :]
        position_index = ((offsets[0] + wd - 1) * (2 * wh - 1) * (2 * ww - 1)
                          + (offsets[1] + wh - 1) * (2 * ww - 1)
                          + offsets[2] + ww - 1)
        self.register_buffer("relative_position_index", position_index, persistent=False)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.projection_dropout = nn.Dropout(projection_dropout)

    def _mask(self, spatial_shape, padded_shape, window, shift, device):
        D, H, W = spatial_shape
        Dp, Hp, Wp = padded_shape
        regions = torch.zeros((1, Dp, Hp, Wp, 1), dtype=torch.long, device=device)
        axes = [((slice(0, -w), slice(-w, -s), slice(-s, None))
                 if s else (slice(None),)) for w, s in zip(window, shift)]
        for region_id, slices in enumerate(product(*axes)):
            regions[(slice(None), *slices, slice(None))] = region_id
        region_windows = partition_windows(regions, window).squeeze(-1)
        blocked = region_windows[:, :, None] != region_windows[:, None, :]
        valid = torch.zeros((1, Dp, Hp, Wp, 1), dtype=torch.bool, device=device)
        valid[:, :D, :H, :W] = True
        valid = torch.roll(valid, shifts=tuple(-s for s in shift), dims=(1, 2, 3))
        valid_keys = partition_windows(valid, window).squeeze(-1)
        return blocked | ~valid_keys[:, None, :]

    def forward(self, x):
        B, D, H, W, C = x.shape
        spatial_shape = (D, H, W)
        window = tuple(min(w, size) for w, size in zip(self.window_size, spatial_shape))
        shift = tuple(w // 2 if self.shifted and size > w else 0
                      for w, size in zip(window, spatial_shape))
        pads = tuple((w - size % w) % w for w, size in zip(window, spatial_shape))
        x = functional.pad(x, (0, 0, 0, pads[2], 0, pads[1], 0, pads[0]))
        padded_shape = (D + pads[0], H + pads[1], W + pads[2])
        shifted_x = torch.roll(x, shifts=tuple(-s for s in shift), dims=(1, 2, 3))
        T = partition_windows(shifted_x, window)
        num_windows = T.shape[0] // B
        N = T.shape[1]
        head_dim = C // self.num_heads
        Q = self.W_Q(T).reshape(-1, N, self.num_heads, head_dim).transpose(1, 2)
        K = self.W_K(T).reshape(-1, N, self.num_heads, head_dim).transpose(1, 2)
        V = self.W_V(T).reshape(-1, N, self.num_heads, head_dim).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) * self.scale
        # Preserve the relative-position lookup used by the SwinUNETR backbone.
        bias = self.relative_position_bias_table[
            self.relative_position_index[:N, :N].reshape(-1)
        ].reshape(N, N, self.num_heads).permute(2, 0, 1)
        scores = scores + bias[None]
        blocked = self._mask(spatial_shape, padded_shape, window, shift, x.device)
        scores = scores.reshape(B, num_windows, self.num_heads, N, N)
        scores = scores.masked_fill(blocked[None, :, None], torch.finfo(scores.dtype).min)
        attention = self.attention_dropout(scores.softmax(dim=-1))
        attention = attention.reshape(-1, self.num_heads, N, N)
        attended = (attention @ V).transpose(1, 2).reshape(-1, N, C)
        attended = self.projection_dropout(self.W_O(attended))
        x = reverse_windows(attended, window, (B, *padded_shape, C))
        x = torch.roll(x, shifts=shift, dims=(1, 2, 3))
        return x[:, :D, :H, :W].contiguous()


class WindowTransformerBlock(nn.Module):
    """One W-MSA/SW-MSA pair with all four residual updates in Eq. (3)."""

    def __init__(self, channels, num_heads, window_size=7, mlp_ratio=4.0,
                 dropout=0.0, attention_dropout=0.0):
        super().__init__()
        self.W_MSA = WindowAttention3D(channels, num_heads, window_size,
                                      attention_dropout=attention_dropout,
                                      projection_dropout=dropout)
        self.SW_MSA = WindowAttention3D(channels, num_heads, window_size, shifted=True,
                                       attention_dropout=attention_dropout,
                                       projection_dropout=dropout)
        hidden = int(channels * mlp_ratio)
        self.MLP_w = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(hidden, channels),
                                   nn.Dropout(dropout))
        self.MLP_sw = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(hidden, channels),
                                    nn.Dropout(dropout))
        self.LN_w = nn.LayerNorm(channels)
        self.LN_mlp_w = nn.LayerNorm(channels)
        self.LN_sw = nn.LayerNorm(channels)
        self.LN_mlp_sw = nn.LayerNorm(channels)

    def forward(self, f_previous):
        s_prime = self.W_MSA(self.LN_w(f_previous)) + f_previous
        f_prime = self.MLP_w(self.LN_mlp_w(s_prime)) + s_prime
        s = self.SW_MSA(self.LN_sw(f_prime)) + f_prime
        f = self.MLP_sw(self.LN_mlp_sw(s)) + s
        return f


class PatchMerging3D(nn.Module):
    """Merge neighboring 2 x 2 x 2 tokens and project 8C input channels to 2C."""

    def __init__(self, channels):
        super().__init__()
        self.normalization = nn.LayerNorm(8 * channels)
        self.projection = nn.Linear(8 * channels, 2 * channels, bias=False)

    def forward(self, f):
        _, D, H, W, _ = f.shape
        f = functional.pad(f, (0, 0, 0, W % 2, 0, H % 2, 0, D % 2))
        neighbors = [f[:, d::2, h::2, w::2] for d, h, w in product(range(2), repeat=3)]
        return self.projection(self.normalization(torch.cat(neighbors, dim=-1)))


class FourStageEncoder(nn.Module):
    """C, 2C, 4C, 8C channels at 1/2, 1/4, 1/8, 1/16 resolution.

    depths counts attention sublayers at each scale. Two consecutive sublayers
    form one W-MSA/SW-MSA pair as written in Eq. (3).
    """

    def __init__(self, in_channels=1, feature_size=48, depths=(2, 2, 2, 2),
                 num_heads=(3, 6, 12, 24), window_size=7, mlp_ratio=4.0,
                 dropout=0.0, attention_dropout=0.0):
        super().__init__()
        if len(depths) != 4 or len(num_heads) != 4 or any(d < 2 or d % 2 for d in depths):
            raise ValueError("Four stages with complete W-MSA/SW-MSA pairs are required.")
        self.patch_embed = nn.Conv3d(in_channels, feature_size, kernel_size=2, stride=2)
        self.patch_normalization = nn.Identity()
        channels = [feature_size * 2 ** i for i in range(4)]
        self.stages = nn.ModuleList(
            nn.Sequential(*[WindowTransformerBlock(c, h, window_size, mlp_ratio,
                                                    dropout, attention_dropout)
                            for _ in range(depth // 2)])
            for c, h, depth in zip(channels, num_heads, depths)
        )
        self.patch_mergers = nn.ModuleList(PatchMerging3D(c) for c in channels[:-1])

    def forward(self, U):
        f = self.patch_normalization(self.patch_embed(U).movedim(1, -1))
        f = self.stages[0](f)
        features = [f.movedim(-1, 1).contiguous()]
        for merger, stage in zip(self.patch_mergers, self.stages[1:]):
            f = stage(merger(f))
            features.append(f.movedim(-1, 1).contiguous())
        return tuple(features)
