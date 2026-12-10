from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        if dimension % 2:
            raise ValueError("time_embedding_dim must be even")
        self.dimension = dimension

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        scale = math.log(10000) / max(half - 1, 1)
        frequencies = torch.exp(
            -scale * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        )
        angles = timesteps.float()[:, None] * frequencies[None]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


def _time_mlp(dimension: int) -> nn.Sequential:
    return nn.Sequential(
        SinusoidalTimeEmbedding(dimension),
        nn.Linear(dimension, dimension),
        nn.SiLU(),
        nn.Linear(dimension, dimension),
    )


class STResBlock(nn.Module):
    """A residual block operating on (B, C, T, H, W) tensors."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_channels), in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_channels))
        self.norm2 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Conv3d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, inputs: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(inputs)))
        hidden = hidden + self.time_projection(time_embedding)[:, :, None, None, None]
        hidden = self.conv2(self.dropout(F.silu(self.norm2(hidden))))
        return hidden + self.skip(inputs)


class TemporalAttention(nn.Module):
    """Attention over time independently at each spatial location."""

    def __init__(self, channels: int, heads: int):
        super().__init__()
        if channels % heads:
            raise ValueError(f"{channels=} must be divisible by {heads=}")
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, channels, frames, height, width = inputs.shape
        normalized = self.norm(inputs)
        sequence = normalized.permute(0, 3, 4, 2, 1).reshape(
            batch * height * width, frames, channels
        )
        attended, _ = self.attention(sequence, sequence, sequence, need_weights=False)
        attended = attended.reshape(batch, height, width, frames, channels)
        attended = attended.permute(0, 4, 3, 1, 2)
        return inputs + attended


class STDownsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, temporal_stride: int):
        super().__init__()
        if temporal_stride not in (1, 2):
            raise ValueError("temporal downsampling stride must be 1 or 2")
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            3,
            stride=(temporal_stride, 2, 2),
            padding=1,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.conv(inputs)


class STUNet(nn.Module):
    """Space-time U-Net for one-frame diffusion reconstruction.

    The network receives a temporal event window and a noisy target image. The
    noisy image is repeated over the temporal axis and concatenated with the
    event sequence. The decoder produces a temporal feature volume and selects
    the configured target frame, yielding one predicted noise image.
    """

    def __init__(
        self,
        *,
        image_size: int,
        temporal_length: int,
        channels: Sequence[int],
        temporal_downsample: Sequence[int],
        attention_resolutions: Sequence[int],
        time_embedding_dim: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        gradient_checkpointing: bool = False,
        target_index: int = -1,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.temporal_length = int(temporal_length)
        self.channels = tuple(int(value) for value in channels)
        self.temporal_downsample = tuple(int(value) for value in temporal_downsample)
        self.attention_resolutions = {int(value) for value in attention_resolutions}
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.target_index = int(target_index)
        if len(self.channels) < 2:
            raise ValueError("At least two channel levels are required")
        if len(self.temporal_downsample) != len(self.channels) - 1:
            raise ValueError(
                "temporal_downsample must contain one stride per downsampling level"
            )
        divisor = 2 ** (len(self.channels) - 1)
        if self.image_size % divisor:
            raise ValueError(f"image_size must be divisible by {divisor}")
        if self.temporal_length < 1:
            raise ValueError("temporal_length must be positive")
        if not -self.temporal_length <= self.target_index < self.temporal_length:
            raise ValueError("target_index is outside the temporal input window")

        self.time_embedding = _time_mlp(time_embedding_dim)
        # Channel 0 is the event sequence; channel 1 is the repeated noisy image.
        self.input_conv = nn.Conv3d(2, self.channels[0], 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.down_attentions = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        current_resolution = self.image_size
        for level, channel in enumerate(self.channels):
            self.down_blocks.append(STResBlock(channel, channel, time_embedding_dim, dropout))
            self.down_attentions.append(
                TemporalAttention(channel, num_heads)
                if current_resolution in self.attention_resolutions
                else nn.Identity()
            )
            if level < len(self.channels) - 1:
                self.downsamples.append(
                    STDownsample(channel, self.channels[level + 1], self.temporal_downsample[level])
                )
                current_resolution //= 2

        deepest = self.channels[-1]
        self.mid_block1 = STResBlock(deepest, deepest, time_embedding_dim, dropout)
        self.mid_attention = (
            TemporalAttention(deepest, num_heads)
            if current_resolution in self.attention_resolutions
            else nn.Identity()
        )
        self.mid_block2 = STResBlock(deepest, deepest, time_embedding_dim, dropout)

        self.up_blocks = nn.ModuleList()
        self.up_attentions = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        for level in reversed(range(len(self.channels))):
            channel = self.channels[level]
            self.up_blocks.append(STResBlock(channel * 2, channel, time_embedding_dim, dropout))
            resolution = self.image_size // (2**level)
            self.up_attentions.append(
                TemporalAttention(channel, num_heads)
                if resolution in self.attention_resolutions
                else nn.Identity()
            )
            self.up_convs.append(
                nn.Conv3d(channel, self.channels[level - 1], 3, padding=1)
                if level > 0
                else nn.Identity()
            )

        self.output_norm = nn.GroupNorm(_groups(self.channels[0]), self.channels[0])
        self.output_conv = nn.Conv3d(self.channels[0], 1, 3, padding=1)

    def _resblock(
        self, block: nn.Module, inputs: torch.Tensor, time_embedding: torch.Tensor
    ) -> torch.Tensor:
        if self.gradient_checkpointing and self.training:
            return checkpoint(block, inputs, time_embedding, use_reentrant=False)
        return block(inputs, time_embedding)

    def _attention(self, block: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        if isinstance(block, nn.Identity):
            return inputs
        if self.gradient_checkpointing and self.training:
            return checkpoint(block, inputs, use_reentrant=False)
        return block(inputs)

    def _input_volume(
        self, noisy: torch.Tensor, condition: torch.Tensor | None
    ) -> torch.Tensor:
        if noisy.ndim != 4:
            raise ValueError(f"noisy must have shape (B,C,H,W), got {tuple(noisy.shape)}")
        if noisy.shape[1] != 1:
            raise ValueError("The ST-UNet currently expects one grayscale target channel")
        if condition is None:
            condition = torch.zeros(
                noisy.shape[0],
                self.temporal_length,
                1,
                noisy.shape[2],
                noisy.shape[3],
                device=noisy.device,
                dtype=noisy.dtype,
            )
        if condition.ndim != 5 or condition.shape[1] != self.temporal_length:
            raise ValueError(
                "condition must have shape "
                f"(B,{self.temporal_length},1,H,W), got {tuple(condition.shape)}"
            )
        events = condition.permute(0, 2, 1, 3, 4)
        repeated_noisy = noisy.unsqueeze(2).expand(-1, -1, self.temporal_length, -1, -1)
        return torch.cat((events, repeated_noisy), dim=1)

    def forward(
        self,
        noisy: torch.Tensor,
        timesteps: torch.Tensor,
        condition: torch.Tensor | None = None,
        *,
        controls: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        time_embedding = self.time_embedding(timesteps)
        hidden = self.input_conv(self._input_volume(noisy, condition))
        control_skips, control_mid = controls if controls is not None else (None, None)

        skips: list[torch.Tensor] = []
        for level, (block, attention) in enumerate(
            zip(self.down_blocks, self.down_attentions)
        ):
            hidden = self._resblock(block, hidden, time_embedding)
            hidden = self._attention(attention, hidden)
            if control_skips is not None:
                hidden = hidden + control_skips[level]
            skips.append(hidden)
            if level < len(self.downsamples):
                hidden = self.downsamples[level](hidden)

        hidden = self._resblock(self.mid_block1, hidden, time_embedding)
        hidden = self._attention(self.mid_attention, hidden)
        hidden = self._resblock(self.mid_block2, hidden, time_embedding)
        if control_mid is not None:
            hidden = hidden + control_mid

        for index, level in enumerate(reversed(range(len(self.channels)))):
            target_shape = skips[level].shape[-3:]
            if hidden.shape[-3:] != target_shape:
                hidden = F.interpolate(hidden, size=target_shape, mode="trilinear", align_corners=False)
            hidden = torch.cat((hidden, skips[level]), dim=1)
            hidden = self._resblock(self.up_blocks[index], hidden, time_embedding)
            hidden = self._attention(self.up_attentions[index], hidden)
            if level > 0:
                next_shape = skips[level - 1].shape[-3:]
                hidden = F.interpolate(hidden, size=next_shape, mode="trilinear", align_corners=False)
                hidden = self.up_convs[index](hidden)

        output = self.output_conv(F.silu(self.output_norm(hidden)))
        return output[:, :, self.target_index]


def _zero_conv(channels: int) -> nn.Conv3d:
    layer = nn.Conv3d(channels, channels, 1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class STConditionEncoder(nn.Module):
    """Control branch that mirrors the ST-UNet encoder."""

    def __init__(self, base: STUNet, time_embedding_dim: int, dropout: float):
        super().__init__()
        self.gradient_checkpointing = base.gradient_checkpointing
        self.temporal_length = base.temporal_length
        self.input_conv = nn.Conv3d(2, base.channels[0], 3, padding=1)
        self.time_embedding = _time_mlp(time_embedding_dim)
        self.blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.zero_skips = nn.ModuleList()
        for level, channel in enumerate(base.channels):
            self.blocks.append(STResBlock(channel, channel, time_embedding_dim, dropout))
            self.zero_skips.append(_zero_conv(channel))
            if level < len(base.channels) - 1:
                self.downsamples.append(
                    STDownsample(channel, base.channels[level + 1], base.temporal_downsample[level])
                )
        deepest = base.channels[-1]
        self.mid = STResBlock(deepest, deepest, time_embedding_dim, dropout)
        self.zero_mid = _zero_conv(deepest)

    def _input_volume(self, noisy: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        if condition.ndim != 5 or condition.shape[1] != self.temporal_length:
            raise ValueError(
                f"condition must have shape (B,{self.temporal_length},1,H,W), "
                f"got {tuple(condition.shape)}"
            )
        repeated_noisy = noisy.unsqueeze(2).expand(-1, -1, self.temporal_length, -1, -1)
        return torch.cat((condition.permute(0, 2, 1, 3, 4), repeated_noisy), dim=1)

    def _block(
        self, block: nn.Module, inputs: torch.Tensor, time_embedding: torch.Tensor
    ) -> torch.Tensor:
        if self.gradient_checkpointing and self.training:
            return checkpoint(block, inputs, time_embedding, use_reentrant=False)
        return block(inputs, time_embedding)

    def forward(
        self, noisy: torch.Tensor, condition: torch.Tensor, timesteps: torch.Tensor
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        time_embedding = self.time_embedding(timesteps)
        hidden = self.input_conv(self._input_volume(noisy, condition))
        controls: list[torch.Tensor] = []
        for level, block in enumerate(self.blocks):
            hidden = self._block(block, hidden, time_embedding)
            controls.append(self.zero_skips[level](hidden))
            if level < len(self.downsamples):
                hidden = self.downsamples[level](hidden)
        hidden = self._block(self.mid, hidden, time_embedding)
        return controls, self.zero_mid(hidden)


class STConditionalDiffusionModel(nn.Module):
    def __init__(self, base: STUNet, *, time_embedding_dim: int, dropout: float):
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.control = STConditionEncoder(base, time_embedding_dim, dropout)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(
        self, noisy: torch.Tensor, condition: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        controls = self.control(noisy, condition, timesteps)
        return self.base(noisy, timesteps, condition, controls=controls)


def stunet_from_config(config: dict) -> STUNet:
    return STUNet(
        image_size=config["image_size"],
        temporal_length=config["temporal_length"],
        channels=config["channels"],
        temporal_downsample=config.get("temporal_downsample", [2] * (len(config["channels"]) - 1)),
        attention_resolutions=config.get("attention_resolutions", []),
        time_embedding_dim=config.get("time_embedding_dim", 256),
        num_heads=config.get("num_heads", 4),
        dropout=config.get("dropout", 0.0),
        gradient_checkpointing=config.get("gradient_checkpointing", False),
        target_index=config.get("target_index", -1),
    )


def st_conditional_from_config(base: STUNet, config: dict) -> STConditionalDiffusionModel:
    return STConditionalDiffusionModel(
        base,
        time_embedding_dim=config.get("time_embedding_dim", 256),
        dropout=config.get("dropout", 0.0),
    )
